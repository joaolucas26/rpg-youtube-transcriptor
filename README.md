# RPG YouTube Transcriptor

Pipeline local e automatizado para **baixar sessões de RPG do YouTube**, **identificar quem está falando** (diarização de vozes por personagem), **transcrever com Whisper Turbo** e **gerar um resumo detalhado em fases via Ollama (`qwen3.5:9b`)** — tudo rodando localmente na sua GPU, sem custos de API externa.

---

## Fluxo da Aplicação

```mermaid
flowchart TD
    A["URL do YouTube"] --> B["Download do áudio (yt-dlp)"]
    B --> C["Segmentação de fala (Silero VAD)"]
    C --> D["Warm-up e identificação de vozes (ECAPA-TDNN)"]
    D --> E["Transcrição em RAM (Whisper Turbo + initial_prompt + anti-eco)"]
    E --> F["Logs por personagem (*_log.txt) + Analytics"]
    F --> G["Consolidação cronológica (<nome_do_video>.txt)"]
    G --> H["Limpeza de RAM/VRAM (libera Whisper, ECAPA-TDNN e VAD)"]
    H --> I["Qwen Etapa 1: Extração de entidades (think=False, JSON)"]
    I --> J["Qwen Etapa 2: Resumo detalhado por fases (think=True)"]
    J --> K["Saída final: <nome_do_video>_resumo.md + qwen_entities.json"]
```

---

## Principais Recursos

- **Identificação de Vozes (Speaker Diarization):**
  - Usa `SpeechBrain ECAPA-TDNN` com samples opcionais em `inputs/sample_audios/` (ou descoberta automática por clusters se `USE_VOICE_SAMPLES = False`).
  - Faz *warm-up* na própria sessão para calibrar os perfis ao microfone/áudio atual.
- **Transcrição Otimizada e Blindada ([utils/transcriber.py](utils/transcriber.py)):**
  - Converte cada trecho de áudio diretamente na **RAM** para `float32` (16 kHz mono), sem gravar arquivos temporários (`temp_chunk.wav`) em disco.
  - Suprime tokens de alfabetos não-latinos diretamente nos logits do Whisper (evitando alucinações em russo, coreano, chinês, etc. sem afetar acentos do português).
  - Bloqueia vazamentos/ecos do `initial_prompt` (`_is_prompt_echo`) mesmo quando o modelo atribui alta confiança (`avg_logprob`).
  - Colapsa loops de gagueira/repetição extrema.
- **Consolidação e Analytics ([utils/merge_audios.py](utils/merge_audios.py), [utils/analytics.py](utils/analytics.py)):**
  - Agrupa falas consecutivas do mesmo falante em turnos fluidos e gera o arquivo consolidado com o nome completo da pasta do vídeo (`<nome_do_video>.txt`).
  - Exporta métricas em CSV, relatório de confiança da diarização e sugere automaticamente trechos limpos em `analytics/suggested_samples/` para melhorar os samples de voz.
  - Suporte a `Ctrl+C` seguro: mesmo interrompendo no meio, salva a transcrição parcial e os relatórios.
- **Pós-processamento Local com Ollama + Qwen ([utils/qwen_processor.py](utils/qwen_processor.py)):**
  - Comunicação direta com a API HTTP do Ollama (`http://127.0.0.1:11434`, sem dependências Python extras e ignorando proxy do sistema).
  - Calibrado para GPUs de **12 GB de VRAM** (ex.: RTX 3060 12GB) com `num_ctx=16384`, blocos cronológicos de ~22k caracteres (sem timestamps na entrada para economizar ~15% de tokens) e liberação automática de VRAM (`keep_alive=0`) ao concluir.
  - **Etapa 1 (`think=False`, somente leitura):** extrai entidades narrativas da sessão em JSON (`analytics/qwen_entities.json`) para enriquecer o contexto da Etapa 2 sem sobrescrever a transcrição.
  - **Etapa 2 (`think=True`, `num_predict=8192`):** gera o resumo detalhado em fases (`## Título da Fase/Cena`) seguindo [inputs/llm_prompt.txt](inputs/llm_prompt.txt), preservando cartas/inscrições literais e filtrando conversas *off-game*.

---

## Estrutura do Projeto

```text
rpg-youtube-transcriptor/
├── server.py                               # Ponto de entrada principal do pipeline completo
├── requirements.txt                        # Dependências Python
├── README.md                               # Documentação do projeto
├── inputs/
│   ├── initial_prompt.txt                  # Prompt fixo enxuto usado pelo Whisper
│   ├── llm_prompt.txt                      # Prompt base usado pelo Qwen para resumir as fases
│   ├── sample_audios/                      # Áudios de referência dos jogadores (ex.: tyr.wav, mestre.wav)
│   └── youtube_original_audio/             # Áudios baixados do YouTube (ignorado pelo git)
├── utils/
│   ├── youtube_downloader.py               # Download de áudio via yt-dlp
│   ├── vad_segmenter.py                    # Detecção de fala via Silero VAD
│   ├── speaker_identifier.py               # Diarização e warm-up com ECAPA-TDNN
│   ├── transcriber.py                      # Whisper Turbo em RAM + filtros anti-alucinação/anti-eco
│   ├── merge_audios.py                     # Ordenação cronológica e merge dos *_log.txt
│   ├── analytics.py                        # Relatórios de qualidade da diarização e sugestão de samples
│   ├── qwen_processor.py                   # Integração local com Ollama (entidades + resumo em fases)
│   └── utils.py                            # Utilitários de timestamp
└── outputs/                                # Saídas por vídeo (ignorado pelo git)
    └── <nome_do_video>/
        ├── transcriptions/
        │   ├── <personagem>_log.txt        # Logs individuais por falante
        │   ├── <nome_do_video>.txt         # Transcrição final consolidada
        │   └── <nome_do_video>_resumo.md   # Resumo detalhado gerado pelo Qwen
        └── analytics/
            ├── analytics_report.txt        # Relatório de confiança da identificação de vozes
            ├── chunks_scores.csv           # Scores por segmento
            ├── qwen_entities.json          # Entidades narrativas extraídas na Etapa 1
            └── suggested_samples/          # Cortes sugeridos para refinar os samples de voz
```

---

## Pré-requisitos e Instalação

1. **Python 3.10+** e GPU NVIDIA com suporte a **CUDA** (recomendado: 12 GB de VRAM para `Whisper Turbo` + `qwen3.5:9b`).
2. **Crie e ative o ambiente virtual:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   *(O FFmpeg é configurado automaticamente via `static_ffmpeg`.)*
3. **Instale o [Ollama](https://ollama.com/) e baixe o modelo Qwen:**
   ```powershell
   ollama pull qwen3.5:9b
   ollama serve
   ```

---

## Configuração

### 1. Samples de voz (`inputs/sample_audios/`)
Coloque um áudio limpo (`.wav`, `.mp3`, `.ogg` ou `.flac`) de 10 a 30 segundos para cada participante nomeado com o nome do personagem (ex.: `mestre.wav`, `tyr.wav`, `yonnah.wav`, `cheng.wav`, `Ka.wav`, `regina.wav`).
- Caso não queira usar samples, defina `USE_VOICE_SAMPLES = False` em [server.py](server.py).

### 2. Prompt do Whisper (`inputs/initial_prompt.txt`)
Mantenha um parágrafo curto e conversacional (3 a 4 frases, ~65–95 palavras) com os nomes dos jogadores, personagens ancorados por classe/função e nomes próprios da campanha.
- Evite listas telegráficas longas (diluem a atenção do Whisper e geram ecos).
- Evite parênteses, colchetes, barras e apelidos curtos de 1 sílaba que colidam com palavras comuns do português.

### 3. Prompt de Resumo (`inputs/llm_prompt.txt`)
Define as regras de resumo da Etapa 2 do Qwen: cobertura completa das cenas, transcrição literal de cartas/inscrições, filtro de *off-game*, combates resumidos com *highlights* e mapeamento explícito `Jogador ↔ Personagem`.

### 4. Flags principais em `server.py`
```python
YOUTUBE_URL = ""              # Deixe vazio para informar no terminal
WHISPER_MODEL = "turbo"       # Modelo do Whisper
MAX_SPEAKERS = 6              # Número máximo de falantes na mesa
USE_VOICE_SAMPLES = True      # Usa samples em inputs/sample_audios/

ENABLE_QWEN_POSTPROCESS = True
QWEN_MODEL = "qwen3.5:9b"
QWEN_APPLY_FIXES = False      # Etapa 1 somente leitura (recomendado para modelos 9B)
QWEN_GENERATE_SUMMARY = True  # Gera <nome_do_video>_resumo.md
```

---

## Como Usar

### Pipeline completo (YouTube → Transcrição → Resumo Qwen)
Com o Ollama ativo (`ollama serve`), execute:
```powershell
python server.py
```
Cole a URL do vídeo do YouTube quando solicitado. Ao final, a transcrição consolidada e o resumo estarão em `outputs/<nome_do_video>/transcriptions/`.

### Rodar apenas o Qwen em uma transcrição já pronta
Você pode executar [utils/qwen_processor.py](utils/qwen_processor.py) de forma avulsa em qualquer `.txt` já transcrito:
```powershell
# Extração de entidades + Resumo detalhado em fases
python -u utils/qwen_processor.py "outputs/<pasta_do_video>/transcriptions/<arquivo>.txt"

# Apenas extração de entidades (Etapa 1)
python -u utils/qwen_processor.py "outputs/<pasta_do_video>/transcriptions/<arquivo>.txt" --no-summary

# Usando outro modelo ou janela de contexto no Ollama
python -u utils/qwen_processor.py "outputs/<pasta_do_video>/transcriptions/<arquivo>.txt" --model qwen3.5:9b --num-ctx 16384
```

### Refazer apenas o merge dos `*_log.txt`
```powershell
python utils/merge_audios.py
```
