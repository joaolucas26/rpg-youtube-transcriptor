from typing import Literal

from pydantic import BaseModel, Field

EntityType = Literal[
    "monstro",
    "npc",
    "local",
    "item",
    "deus/subdeus",
    "enigma",
    "faccao",
    "evento",
]


class ApprovedEntity(BaseModel):
    name: str = Field(
        description="Nome oficial e normalizado da entidade (sem ruido fonetico)."
    )
    type: EntityType = Field(
        description="Categoria narrativa da entidade."
    )
    description: str = Field(
        description="Descricao factual concisa (1 frase) consolidando o que se sabe na sessao."
    )
    aliases: list[str] = Field(
        default_factory=list,
        description="Outros nomes proprios ou variacoes relevantes usadas para a mesma entidade (nunca palavras comuns).",
    )

    needs_review: bool = Field(
        default=False,
        description="Flag indicando se a entidade precisa de revisao manual (ex.: nome ambiguo ou descricao incompleta).",
    )

    review_questions: list[str] = Field(
        default_factory=list,
        description="Lista de perguntas curtas para revisao manual, caso need_review seja True.",
    )



class DiscardedCandidate(BaseModel):
    """Candidato descartado durante a faxina global com justificativa curta."""
    name: str = Field(description="Nome do candidato descartado.")
    reason: str = Field(
        description="Motivo curto do descarte (ex.: ruido fonetico, duplicata, off-game, substantivo comum)."
    )


class ReconcilerOutput(BaseModel):
    """Saida estruturada completa do agente entity_reconciler."""

    approved_entities: list[ApprovedEntity] = Field(
        default_factory=list,
        description="Lista limpa e unificada de entidades narrativas reais da sessao.",
    )
    discarded: list[DiscardedCandidate] = Field(
        default_factory=list,
        description="Lista de candidatos descartados ou absorvidos como duplicatas, com motivo curto.",
    )


WikiEntityType = Literal[
    "monstro",
    "npc",
    "personagem",
    "local",
    "item",
    "deus/subdeus",
    "enigma",
    "faccao",
    "evento",
]


class EntityRelationship(BaseModel):
    """Vinculo narrativo entre duas entidades da campanha."""

    target: str = Field(description="Nome oficial da outra entidade relacionada.")
    relation: str = Field(
        description="Relacao curta e objetiva (ex.: 'ex-parceiro', 'aliado', 'criador', 'rival')."
    )


class WikiEntityUpdate(BaseModel):
    """Atualizacao incremental (delta) de uma ficha na Wikipedia da campanha."""

    name: str = Field(description="Nome oficial e atualizado da entidade.")
    replaces_name: str = Field(
        default="",
        description="Nome exato da ficha antiga caso esta atualizacao renomeie/corrija uma ficha parcial existente; senao vazio.",
    )
    type: WikiEntityType = Field(description="Categoria da entidade na wiki.")
    status: str = Field(
        default="ativo",
        description="Estado atual apos a sessao (ex.: 'ativo', 'aliado', 'vilao', 'suspeito', 'morto', 'desaparecido', 'destruido').",
    )
    new_description: str = Field(
        description="Bio consolidada (1-2 frases) unindo fatos anteriores relevantes com o que esta sessao revelou."
    )
    visual_description: str = Field(
        default="",
        description=(
            "Descricao fisica/visual concreta da entidade (especie, silhueta, vestimentas, "
            "equipamentos, cicatrizes ou tracos marcantes) para uso em futuros prompts de ilustracao. "
            "Para entidades novas, detalhe o maximo que a cronica permitir; se nada visual foi citado, mantenha a anterior ou deixe vazio."
        ),
    )
    summary: str = Field(
        description="Resumo objetivo do que aconteceu com a entidade NESTA sessao."
    )
    change: str = Field(
        default="",
        description="Virada ou revelacao marcante ocorrida nesta sessao (ou vazio se nao houve mudanca relevante).",
    )
    relationships: list[EntityRelationship] = Field(
        default_factory=list,
        description="Vinculos relevantes com outras entidades da campanha.",
    )


class LibrarianOutput(BaseModel):
    """Saida estruturada do agente librarian (apenas deltas da sessao)."""

    updates: list[WikiEntityUpdate] = Field(
        default_factory=list,
        description="Lista de atualizacoes de fichas das entidades com participacao ou desenvolvimento relevante nesta sessao.",
    )


class ValidatorOutput(BaseModel):
    """Saida estruturada do agente validator no loop de reflexao do TL;DR."""

    approved: bool = Field(
        description="True se o resumo executivo passou em todos os criterios; False se precisa de reescrita."
    )
    feedback: str = Field(
        description="Se aprovado, 'OK'. Se reprovado, instrucao curta, direta e acionavel do que o editor deve corrigir."
    )


HighlightEmotion = Literal["tensao", "euforia", "drama", "comedia", "epico", "virada"]


class SessionHighlight(BaseModel):
    """Um momento memoravel da sessao protagonizado por personagens dos jogadores (PJs)."""

    title: str = Field(
        description="Titulo marcante no estilo 'A sessao em que...' ou nome memoravel da cena."
    )
    emotion: HighlightEmotion = Field(
        description="Emocao dominante da cena."
    )
    featured_pcs: list[str] = Field(
        default_factory=list,
        description="Nomes oficiais dos personagens dos jogadores (PJs) em foco nesta cena (obrigatorio ao menos 1 PJ).",
    )
    involved_entities: list[str] = Field(
        default_factory=list,
        description="Nomes exatos de NPCs, monstros, locais ou itens presentes na cena conforme cadastrados na Wiki.",
    )
    visual_moment: str = Field(
        description=(
            "Descricao cinematografica do instante exato congelado (como um quadro de HQ): "
            "acao fisica, postura, expressoes faciais, objetos em cena e ambiente imediato."
        )
    )
    why_memorable: str = Field(
        description="1 frase explicando por que a mesa vai lembrar desse momento."
    )
    margin_quote: str = Field(
        default="",
        description="Frase curta e marcante dita na cena (opcional, para virar anotacao rabiscada na margem do desenho).",
    )


class HighlightDetectorOutput(BaseModel):
    """Saida estruturada do agente highlight_detector (Top 3 melhores momentos da sessao)."""

    highlights: list[SessionHighlight] = Field(
        default_factory=list,
        description="Os 3 momentos mais memoraveis da sessao protagonizados pelos PJs, em ordem de impacto.",
    )


class SceneImagePrompt(BaseModel):
    """Prompt completo de geracao de imagem no estilo caderno de rascunho a lapis."""

    highlight_title: str = Field(
        description="Titulo exato do highlight correspondente."
    )
    emotion: str = Field(
        description="Emocao dominante da cena."
    )
    composition_shot: str = Field(
        description="Enquadramento e angulo de camera escolhidos (ex.: 'dynamic low-angle shot', 'intimate close-up', 'wide dramatic shot')."
    )
    prompt_en: str = Field(
        description=(
            "Prompt completo em ingles pronto para colar em um gerador de imagem, "
            "incorporando as descricoes visuais dos personagens/entidades, a acao congelada, "
            "a emocao, eventuais rabiscos de margem e a estetica de rascunho a lapis com rasuras em folha de papel."
        )
    )
    negative_prompt_en: str = Field(
        description="Elementos visuais a evitar em ingles (ex.: 3D render, glossy digital painting, photorealistic, smooth airbrushed finish, vibrant neon colors)."
    )
    caption_pt: str = Field(
        description="Legenda curta em PT-BR (1-2 frases) explicando qual cena esta sendo ilustrada."
    )


class ImagePromptCreatorOutput(BaseModel):
    """Saida estruturada do agente image_prompt_creator (1 prompt por highlight)."""

    prompts: list[SceneImagePrompt] = Field(
        default_factory=list,
        description="Lista de prompts de imagem correspondentes aos highlights da sessao, variando enquadramentos.",
    )
