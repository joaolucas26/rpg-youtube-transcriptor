"""
Processador pós-transcrição com Ollama + Qwen (ex.: qwen3.5:9b).

Fluxo em 2 chamadas ao Qwen (otimizado para GPU de 12 GB VRAM, como RTX 3060):
1. Extração de Entidades + Mapa de Correções Fonéticas (JSON estrito, think=False):
   - Analisa a transcrição em blocos cronológicos (~6k tokens, num_ctx=16384);
   - Identifica entidades da sessão (NPCs, monstros, locais, itens) e deformações fonéticas
     do Whisper (ex.: "Ivern"/"Iver" -> "Wyvern", "Yonah" -> "Yonnah");
   - Aplica travas de segurança no Python e normaliza a transcrição final e os *_log.txt;
   - Salva relatório de auditoria em analytics/qwen_entities.json.
2. Resumo Detalhado da Sessão (sem perda de cenas nem de cartas literais):
   - Injeta as entidades extraídas + inputs/llm_prompt.txt no system prompt;
   - Resume cada bloco cronológico em fases detalhadas (passando continuidade do bloco anterior);
   - Concatena todas as fases intactas e gera um Panorama Geral no topo;
   - Salva <nome_da_transcricao>_resumo.md.

Uso avulso via terminal:
    python utils/qwen_processor.py "outputs/.../transcriptions/arquivo.txt"
    python utils/qwen_processor.py "outputs/.../transcriptions/arquivo.txt" --no-fixes
"""

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from typing import Optional

# Elenco e entidades fixas da campanha (base canônica para a Etapa 1)
CANONICAL_CAMPAIGN_ENTITIES = [
    "Doug",
    "Douglas",
    "Tyr",
    "Yonnah",
    "Cheng",
    "Ka",
    "Regina",
    "Jorge",
    "Jef",
    "Jeferson",
    "João",
    "Jão",
    "Vince",
    "Milly",
    "Leticia",
    "Mathilds",
    "Lothlórien",
    "Lemúria",
    "Foundry",
]

# Palavras comuns em português que NUNCA devem ser substituídas globalmente via Regex
_UNSAFE_REPLACEMENT_STOPWORDS = {
    "a", "o", "e", "de", "da", "do", "em", "um", "uma", "os", "as", "que", "com",
    "por", "pra", "para", "nao", "não", "sim", "mas", "mais", "bem", "mal", "ele",
    "ela", "nos", "nós", "seu", "sua", "meu", "minha", "isso", "aqui", "ali", "lá",
    "tio", "tiro", "tipo", "cara", "pau", "mato", "cobra", "agua", "água", "fogo",
    "sala", "porta", "mao", "mão", "pe", "pé", "sol", "lua", "ar", "luz", "corpo",
    "vida", "dano", "dado", "tempo", "jogo", "mesa", "voz", "som", "hora", "dia",
    "ano", "vez", "pai", "mae", "mãe", "gato", "rato", "bicho", "gente", "mundo",
    "terra", "pedra", "vento", "gelo", "ouro", "prata", "ferro", "lago", "fonte",
    "vela", "gema", "muda", "galho", "arvore", "árvore", "planta", "raiz", "folha",
    "dragao", "dragão", "cobra", "serpente", "galinha", "escudo", "espada", "anel",
    "magia", "cura", "ficha", "mapa", "grupo", "time", "chefe", "boss", "mestre",
    "deus", "deusa", "templo", "floresta", "parede", "chao", "chão", "teto", "piso",
}

_LINE_PATTERN = re.compile(r"^(\[\d{2}:\d{2}:\d{2},\d{3}\]\s*[^:]+:\s*)(.*)$")
_TIMESTAMP_HHMM_RE = re.compile(r"^\[(\d{2}:\d{2}):\d{2},\d{3}\]")


def _strip_timestamp(line: str) -> str:
    """Remove o prefixo [HH:MM:SS,mmm] da linha para economizar tokens e evitar timestamps no resumo."""
    return re.sub(r"^\[\d{2}:\d{2}:\d{2},\d{3}\]\s*", "", line.strip())


def split_transcript_into_blocks(lines: list[str], max_chars: int = 22000) -> list[dict]:
    """
    Divide a transcrição em blocos cronológicos respeitando sempre quebras de linha.
    Remove os timestamps das falas enviadas ao LLM para reduzir ruído e economizar ~15% de tokens.
    """
    blocks = []
    current_lines: list[str] = []
    current_len = 0

    for line in lines:
        clean_line = _strip_timestamp(line)
        if not clean_line:
            continue
        line_len = len(clean_line) + 1
        if current_lines and (current_len + line_len) > max_chars:
            blocks.append({
                "index": len(blocks) + 1,
                "text": "\n".join(current_lines),
                "line_count": len(current_lines),
            })
            current_lines = []
            current_len = 0

        current_lines.append(clean_line)
        current_len += line_len

    if current_lines:
        blocks.append({
            "index": len(blocks) + 1,
            "text": "\n".join(current_lines),
            "line_count": len(current_lines),
        })

    return blocks


class QwenSessionProcessor:
    """Orquestra as 2 chamadas locais ao Qwen via Ollama HTTP API (sem dependências extras)."""

    def __init__(
        self,
        model: str = "qwen3.5:9b",
        base_url: str = "http://127.0.0.1:11434",
        num_ctx: int = 16384,
        max_chunk_chars: int = 22000,
        timeout: int = 600,
        think: bool = False,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.num_ctx = num_ctx
        self.max_chunk_chars = max_chunk_chars
        self.timeout = timeout
        self.think = think
        # Ignora proxy do sistema operacional para chamadas locais ao Ollama
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def check_connection(self) -> tuple[bool, str]:
        """Verifica se o servidor Ollama está ativo e se o modelo configurado existe localmente."""
        url = f"{self.base_url}/api/tags"
        req = urllib.request.Request(url, method="GET")
        try:
            with self._opener.open(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            return False, f"Ollama inacessível em {self.base_url} ({e}). Execute 'ollama serve'."
        except Exception as e:
            return False, f"Erro ao consultar Ollama: {e}"

        installed = [m.get("name", "") for m in data.get("models", [])]
        # Aceita correspondência exata ou sem tag ':latest'
        if self.model in installed or f"{self.model}:latest" in installed:
            return True, f"Modelo '{self.model}' pronto no Ollama."
        return (
            False,
            f"Modelo '{self.model}' não encontrado no Ollama. Disponíveis: {installed}. "
            f"Execute: ollama pull {self.model}",
        )

    def _chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.25,
        num_predict: int = 4096,
        json_mode: bool = False,
        keep_alive: str | int = "5m",
        think: Optional[bool] = None,
    ) -> str:
        """Executa uma chamada síncrona ao endpoint /api/chat do Ollama."""
        use_think = self.think if think is None else think
        payload = {
            "model": self.model,
            "stream": False,
            "think": use_think,
            "keep_alive": keep_alive,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": temperature,
                "top_p": 0.9,
                "num_predict": num_predict,
            },
        }
        if json_mode:
            payload["format"] = "json"

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=self.timeout) as resp:
            result = json.loads(resp.read().decode("utf-8"))

        content = result.get("message", {}).get("content", "").strip()
        # Fallback defensivo: remove eventual bloco <think>...</think> caso a versão do Ollama o embuta no content
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        return content

    def unload_model(self) -> None:
        """Solicita ao Ollama que libere imediatamente o modelo da VRAM."""
        payload = json.dumps({"model": self.model, "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=15):
                pass
        except Exception:
            pass

    # =========================================================================
    # ETAPA 1: EXTRAÇÃO DE ENTIDADES DA SESSÃO (SOMENTE LEITURA POR PADRÃO)
    # =========================================================================
    def _build_entity_extraction_system_prompt(self) -> str:
        return (
            "Você é um assistente de RPG de mesa (D&D em PT-BR). Sua tarefa é ler um trecho da transcrição "
            "e retornar APENAS um objeto JSON válido com a chave 'entities': uma lista das entidades NARRATIVAS "
            "importantes que aparecem NESTE trecho (monstros, NPCs, deuses, locais, itens mágicos/de puzzle e enigmas).\n\n"
            "Formato obrigatório de cada item em 'entities':\n"
            "{\"name\": \"Nome Correto\", \"type\": \"monstro|npc|local|item|deus|enigma\", \"note\": \"descrição breve de 1 frase\"}\n\n"
            "ELENCO FIXO DA MESA (NÃO inclua jogadores nem ferramentas off-game na lista):\n"
            "- Mestre (narrador): Doug / Douglas\n"
            "- Personagens jogáveis: Tyr (paladino, jogador Jef), Yonnah (feiticeira do caos, jogadora Milly), "
            "Cheng (monge cego, jogador Vince), Ka (druida, jogador João/Jão), "
            "Regina (patrulheira, jogadora Leticia/Lê) e seu furão Jorge.\n"
            "- Mundo/Templo: Lemúria, floresta de Lothlórien, deusa Mathilds.\n\n"
            "REGRAS:\n"
            "- NÃO inclua os jogadores (Doug, Vince, Milly, Jef, João, Leticia), nem os 6 personagens jogáveis "
            "(eles já estão fixos no prompt de resumo), nem ferramentas off-game (Foundry, Google Drive, WhatsApp, Meet, Valheim).\n"
            "- Foque apenas em monstros, NPCs, locais/salas do templo, itens especiais e enigmas/cartas desta sessão.\n"
            "- Responda EXCLUSIVAMENTE com o JSON {\"entities\": [...]}, sem explicações."
        )

    @staticmethod
    def _sanitize_replacements(raw_replacements: dict) -> dict[str, list[str]]:
        """Aplica travas de segurança para impedir substituições destrutivas no texto."""
        canonical_lower = {c.lower() for c in CANONICAL_CAMPAIGN_ENTITIES}
        safe: dict[str, list[str]] = {}
        seen_wrong_lower: set[str] = set()

        for correct, variants in raw_replacements.items():
            if not isinstance(correct, str) or not isinstance(variants, list):
                continue
            correct_clean = correct.strip()
            if not correct_clean:
                continue

            clean_variants: list[str] = []
            for v in variants:
                if not isinstance(v, str):
                    continue
                v_clean = v.strip()
                v_lower = v_clean.lower()

                # Bloqueia strings vazias, curtas demais (<3 chars), stopwords comuns ou auto-substituição
                if len(v_clean) < 3:
                    continue
                if v_lower == correct_clean.lower():
                    continue
                if v_lower in _UNSAFE_REPLACEMENT_STOPWORDS:
                    continue
                # Nunca sobrescreve um nome oficial da campanha por outro
                if v_lower in canonical_lower:
                    continue
                # Evita conflito se a mesma variante foi atribuída a duas entidades diferentes
                if v_lower in seen_wrong_lower:
                    continue

                seen_wrong_lower.add(v_lower)
                clean_variants.append(v_clean)

            if clean_variants:
                safe[correct_clean] = clean_variants

        return safe

    def extract_entities_and_fixes(
        self,
        transcript_path: str,
        analytics_folder: Optional[str] = None,
    ) -> dict:
        """Etapa 1: extrai entidades da sessão e mapa seguro de correções fonéticas."""
        with open(transcript_path, "r", encoding="utf-8") as f:
            lines = [line.rstrip("\r\n") for line in f if line.strip()]

        blocks = split_transcript_into_blocks(lines, max_chars=self.max_chunk_chars)
        sys_prompt = self._build_entity_extraction_system_prompt()

        merged_entities: dict[str, dict] = {}
        merged_raw_replacements: dict[str, set[str]] = {}

        print(f"\n🔎 [Qwen Etapa 1/2] Extraindo entidades em {len(blocks)} blocos ({self.model})...", flush=True)

        for block in blocks:
            print(
                f"   → Bloco {block['index']}/{len(blocks)} "
                f"({block['line_count']} falas, {len(block['text']):,} chars)...",
                flush=True,
            )
            user_prompt = (
                f"Analise o bloco {block['index']}/{len(blocks)} "
                f"e extraia as entidades narrativas em JSON:\n\n{block['text']}"
            )
            raw_resp = self._chat(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                temperature=0.1,
                num_predict=1024,
                json_mode=True,
            )

            try:
                parsed = json.loads(raw_resp)
            except json.JSONDecodeError:
                print(f"   ⚠️ Bloco {block['index']} retornou JSON inválido; ignorando este bloco na extração.", flush=True)
                continue

            for ent in parsed.get("entities", []):
                if not isinstance(ent, dict):
                    continue
                name = str(ent.get("name", "")).strip()
                if not name:
                    continue
                key = name.lower()
                if key not in merged_entities:
                    merged_entities[key] = {
                        "name": name,
                        "type": str(ent.get("type", "conceito")).strip(),
                        "note": str(ent.get("note", "")).strip(),
                    }

            repls = parsed.get("replacements", {})
            if isinstance(repls, dict):
                for correct, variants in repls.items():
                    if not isinstance(correct, str) or not isinstance(variants, list):
                        continue
                    c_clean = correct.strip()
                    if not c_clean:
                        continue
                    merged_raw_replacements.setdefault(c_clean, set())
                    for v in variants:
                        if isinstance(v, str) and v.strip():
                            merged_raw_replacements[c_clean].add(v.strip())

        safe_replacements = self._sanitize_replacements(
            {k: sorted(v) for k, v in merged_raw_replacements.items()}
        )
        entities_list = sorted(merged_entities.values(), key=lambda x: x["name"].lower())

        result = {
            "entities": entities_list,
            "replacements": safe_replacements,
            "blocks_processed": len(blocks),
        }

        if analytics_folder:
            os.makedirs(analytics_folder, exist_ok=True)
            audit_path = os.path.join(analytics_folder, "qwen_entities.json")
            with open(audit_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"   💾 Entidades salvas em: '{audit_path}'", flush=True)

        print(
            f"   ✅ Etapa 1 concluída: {len(entities_list)} entidades narrativas identificadas.",
            flush=True,
        )
        return result

    @staticmethod
    def apply_replacements_to_folder(
        transcript_path: str,
        replacements: dict[str, list[str]],
        update_logs: bool = True,
    ) -> dict[str, int]:
        """
        Aplica substituições com fronteira de palavra APENAS no corpo da fala
        (preservando timestamps e prefixos de falantes) no consolidado e nos *_log.txt.
        """
        if not replacements:
            return {}

        # Ordena variantes da mais longa para a mais curta para evitar substituições parciais
        compiled_rules: list[tuple[re.Pattern, str, str]] = []
        for correct, variants in replacements.items():
            for variant in sorted(variants, key=len, reverse=True):
                # Usa case-insensitive para variantes de 4+ letras; case-sensitive para siglas de 3 letras (ex.: CEP)
                flags = re.IGNORECASE if len(variant) >= 4 else 0
                pat = re.compile(rf"(?<!\w){re.escape(variant)}(?!\w)", flags)
                compiled_rules.append((pat, correct, variant))

        folder = os.path.dirname(transcript_path)
        target_files = [transcript_path]
        if update_logs and os.path.isdir(folder):
            for fname in sorted(os.listdir(folder)):
                if fname.endswith("_log.txt"):
                    target_files.append(os.path.join(folder, fname))

        counts_by_file: dict[str, int] = {}
        for fpath in target_files:
            if not os.path.exists(fpath):
                continue
            with open(fpath, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()

            new_lines = []
            file_changes = 0
            for line in lines:
                m = _LINE_PATTERN.match(line)
                if not m:
                    new_lines.append(line)
                    continue
                prefix, body = m.group(1), m.group(2)
                for pat, correct, _ in compiled_rules:
                    body, n = pat.subn(correct, body)
                    file_changes += n
                new_lines.append(prefix + body)

            if file_changes > 0:
                with open(fpath, "w", encoding="utf-8", newline="\n") as f:
                    f.write("\n".join(new_lines) + "\n")
            counts_by_file[os.path.basename(fpath)] = file_changes

        return counts_by_file

    # =========================================================================
    # ETAPA 2: RESUMO DETALHADO EM FASES + PANORAMA GERAL
    # =========================================================================
    @staticmethod
    def _load_base_summary_prompt(llm_prompt_path: str) -> str:
        if os.path.exists(llm_prompt_path):
            with open(llm_prompt_path, "r", encoding="utf-8") as f:
                return f.read().strip()
        return (
            "Você é um cronista de RPG de mesa. Resuma detalhadamente todas as cenas em tópicos "
            "cronológicos (## [HH:MM]–[HH:MM] — Título), preservando cartas/inscrições literalmente "
            "e filtrando conversas off-game. Responda em PT-BR."
        )

    def _build_summary_system_prompt(self, llm_prompt_path: str, entities: list[dict]) -> str:
        base_prompt = self._load_base_summary_prompt(llm_prompt_path)
        if not entities:
            return base_prompt

        ent_lines = []
        for ent in entities:
            name = ent.get("name", "")
            etype = ent.get("type", "")
            note = ent.get("note", "")
            if note:
                ent_lines.append(f"- **{name}** ({etype}): {note}")
            else:
                ent_lines.append(f"- **{name}** ({etype})")

        return (
            f"{base_prompt}\n\n"
            "--- ENTIDADES E TERMOS IDENTIFICADOS NESTA SESSÃO (use exatamente esta grafia) ---\n"
            + "\n".join(ent_lines)
        )

    def summarize_session(
        self,
        transcript_path: str,
        entities: list[dict],
        llm_prompt_path: str = os.path.join("inputs", "llm_prompt.txt"),
        output_path: Optional[str] = None,
    ) -> str:
        """
        Etapa 2: resume a transcrição bloco a bloco preservando todas as cenas e cartas literais,
        concatena as fases cronologicamente e gera um Panorama Geral no topo.
        """
        with open(transcript_path, "r", encoding="utf-8") as f:
            lines = [line.rstrip("\r\n") for line in f if line.strip()]

        blocks = split_transcript_into_blocks(lines, max_chars=self.max_chunk_chars)
        sys_prompt = self._build_summary_system_prompt(llm_prompt_path, entities)

        print(f"\n📝 [Qwen Etapa 2/2] Gerando resumo detalhado em {len(blocks)} blocos ({self.model})...", flush=True)

        block_summaries: list[str] = []
        rolling_context = ""

        for block in blocks:
            print(
                f"   → Resumindo bloco {block['index']}/{len(blocks)} "
                f"({block['line_count']} falas)...",
                flush=True,
            )
            continuity_note = ""
            if rolling_context:
                continuity_note = (
                    "CONTEXTO DO FIM DO BLOCO ANTERIOR (apenas para continuidade — NÃO repita essas cenas, "
                    f"continue a partir daqui):\n{rolling_context}\n\n"
                )

            user_prompt = (
                f"{continuity_note}"
                f"TRANSCRIÇÃO — PARTE {block['index']} DE {len(blocks)}\n"
                "Gere os tópicos de fases (## Título da Fase/Cena, sem timestamps) cobrindo TODAS as cenas deste trecho:\n\n"
                f"{block['text']}"
            )

            is_last_block = block["index"] == len(blocks)
            part_md = self._chat(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                temperature=0.25,
                num_predict=8192,
                json_mode=False,
                keep_alive=0 if is_last_block else "5m",  # Libera a VRAM ao finalizar o último bloco
                think=True,
            )
            block_summaries.append(part_md)

            # Guarda as últimas ~500 chars do resumo atual como gancho de continuidade para o próximo bloco
            rolling_context = part_md[-500:] if len(part_md) > 500 else part_md

        full_phases_md = "\n\n".join(block_summaries)

        session_title = os.path.splitext(os.path.basename(transcript_path))[0]
        final_md = f"# Resumo da Sessão — {session_title}\n\n{full_phases_md}\n"

        if not output_path:
            output_path = os.path.splitext(transcript_path)[0] + "_resumo.md"

        with open(output_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(final_md)

        print(f"   ✅ Resumo salvo em: '{output_path}'", flush=True)
        return output_path

    def process_session(
        self,
        transcript_path: str,
        analytics_folder: Optional[str] = None,
        llm_prompt_path: str = os.path.join("inputs", "llm_prompt.txt"),
        apply_fixes: bool = False,
        generate_summary: bool = True,
    ) -> dict:
        """Executa o fluxo completo pós-transcrição com Qwen (Etapa 1: Entidades + Etapa 2: Resumo)."""
        if not os.path.exists(transcript_path):
            raise FileNotFoundError(f"Transcrição não encontrada: {transcript_path}")

        ok, msg = self.check_connection()
        if not ok:
            raise ConnectionError(msg)
        print(f"🤖 {msg}", flush=True)

        stage1 = self.extract_entities_and_fixes(transcript_path, analytics_folder=analytics_folder)

        replacement_counts = {}
        if apply_fixes and stage1["replacements"]:
            replacement_counts = self.apply_replacements_to_folder(
                transcript_path, stage1["replacements"], update_logs=True
            )
            total_applied = replacement_counts.get(os.path.basename(transcript_path), 0)
            print(f"   🧹 Limpeza aplicada: {total_applied} substituições na transcrição final.", flush=True)

        summary_path = None
        if generate_summary:
            summary_path = self.summarize_session(
                transcript_path=transcript_path,
                entities=stage1["entities"],
                llm_prompt_path=llm_prompt_path,
            )
        else:
            self.unload_model()

        return {
            "entities_count": len(stage1["entities"]),
            "replacements": stage1["replacements"],
            "replacement_counts": replacement_counts,
            "summary_path": summary_path,
        }


def main():
    parser = argparse.ArgumentParser(
        description="Pós-processamento de transcrições de RPG com Ollama + Qwen (entidades, limpeza e resumo)."
    )
    parser.add_argument("transcript", help="Caminho para o arquivo .txt da transcrição consolidada.")
    parser.add_argument("--model", default="qwen3.5:9b", help="Modelo Ollama (padrão: qwen3.5:9b).")
    parser.add_argument("--prompt", default=os.path.join("inputs", "llm_prompt.txt"), help="Prompt base de resumo.")
    parser.add_argument("--apply-fixes", action="store_true", help="Aplica substituições sugeridas nos arquivos .txt (desativado por padrão).")
    parser.add_argument("--no-summary", action="store_true", help="Executa apenas a Etapa 1 (extração de entidades).")
    parser.add_argument("--num-ctx", type=int, default=16384, help="Janela de contexto Ollama (padrão: 16384).")
    args = parser.parse_args()

    # Infere a pasta analytics/ irmã de transcriptions/ se existir
    parent_dir = os.path.dirname(os.path.abspath(args.transcript))
    analytics_dir = None
    if os.path.basename(parent_dir).lower() == "transcriptions":
        analytics_dir = os.path.join(os.path.dirname(parent_dir), "analytics")

    processor = QwenSessionProcessor(model=args.model, num_ctx=args.num_ctx)
    try:
        res = processor.process_session(
            transcript_path=args.transcript,
            analytics_folder=analytics_dir,
            llm_prompt_path=args.prompt,
            apply_fixes=args.apply_fixes,
            generate_summary=not args.no_summary,
        )
        print("\n✅ Processamento Qwen finalizado!")
        print(f"   Entidades: {res['entities_count']}")
        if res["summary_path"]:
            print(f"   Resumo:    {res['summary_path']}")
    except Exception as e:
        print(f"\n❌ Falha no processamento Qwen: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
