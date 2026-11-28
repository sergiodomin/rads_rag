"""Conservative entry checks for documentary queries."""

import re

from radiology_rag.retrieval.hybrid import fold, normalize_question, query_intent

PERSONAL = re.compile(
    r"\b(?:tengo (?:una?|la) (?:lesion|nodulo|masa)|mi (?:lesion|informe|resonancia|rm)|"
    r"me (?:brilla|detectaron|encontraron|han detectado|han encontrado|han visto)|"
    r"my (?:lesion|scan|mri|report)|i have (?:a |an )?(?:lesion|nodule|mass))\b"
)
PROSTATE = re.compile(r"\b(?:prostat\w*|zona (?:periferica|transicional|de transicion))\b")
BREAST = re.compile(r"\b(?:mama|mamas|mamari\w*|breast|mamograf\w*|mammogra\w*)\b")
MODALITIES = {
    "CEM": re.compile(r"\b(?:cem|(?:mamografia|mammography) con contraste|"
                      r"contrast.enhanced mammography)\b"),
    "Mamografía": re.compile(r"\b(?:mamograf\w*|mammogra\w*|tomosintesis|tomosynthesis)\b"),
    "Ecografía": re.compile(r"\b(?:ecogra\w*|ultrason\w*|ultrasound|sonogra\w*)\b"),
    "Resonancia magnética": re.compile(r"\b(?:rm|mri|resonancia|magnetic resonance)\b"),
}
CHARACTERIZATION = re.compile(r"\b(?:clasific\w*|caracteriz\w*|describ\w*|descriptor\w*|"
                              r"valor\w*|assess\w*|evalu\w*)\b")
CALCIFICATION = re.compile(r"\b(?:micro|macro)?calcifica(?:cion(?:es)?|tions?)\b")
FINDING = re.compile(r"\b(?:lesion\w*|hallazgo\w*|findings?|masas?|mass(?:es)?|nodulo\w*)\b")
MODALITY_REPLY = re.compile(
    r"(?:ok\s*,?\s*)?(?:la (?:misma )?pregunta(?: que te hice antes)?\s*,?\s*(?:pero\s+)?"
    r"|(?:y|ahora|lo mismo)\s+)?(?:en\s+|para\s+)?(.+?)"
)


def modality_reply(question):
    text = fold(question).strip(" ¿?¡!.")
    match = MODALITY_REPLY.fullmatch(text)
    if match:
        for modality, pattern in MODALITIES.items():
            if pattern.fullmatch(match[1]):
                return modality
    return None


def previous_topic(history):
    for item in reversed(history):
        if item["role"] == "user":
            topic = item["content"].strip()
            if topic and not modality_reply(topic):
                return topic
    return ""


def breast_modalities(text):
    text = fold(text)
    modalities = set()
    for label, pattern in MODALITIES.items():
        if pattern.search(text):
            modalities.add(label)
            if label == "CEM":
                text = pattern.sub("", text)
    return modalities


def breast_modality_scope(question):
    modalities = breast_modalities(question)
    if len(modalities) == 1:
        return next(iter(modalities)), None
    text = fold(question)
    if (not modalities and CHARACTERIZATION.search(text)
            and (FINDING.search(text) or CALCIFICATION.search(text))):
        return None, "modality_unclear"
    return None, None


def source_matches_modality(source, modality):
    # Structured section titles and table headings identify the modality in the BI-RADS review.
    paths = source.get("section_paths", source.get("sections", []))
    labels = [path[0] for path in paths if path]
    if source.get("table_row") is not None:
        heading = source.get("text", "").splitlines()[:1]
        if heading and "assessment categories" in fold(heading[0]):
            return False  # The combined CEM/assessment table also has modality-neutral rows.
        labels.extend(heading)
    if source.get("evidence_type") == "image":
        labels.append(source.get("title", ""))
    return breast_modalities(" ".join(labels)) == {modality}


def source_mentions_calcification(source):
    body = source.get("text", "")
    if source.get("table_row") is not None:
        # Shared table notes can mention unrelated findings.
        headings = body.splitlines()[:1]
        headings.extend(line for line in body.splitlines()[1:2] if line.startswith("Subsection:"))
        body = " ".join([*headings, *source.get("table_cells", [])])
    return bool(CALCIFICATION.search(fold(body)))


def documentary_scope(question, selected):
    normalized, _ = normalize_question(question)
    text = fold(normalized)
    named, _ = query_intent(normalized)
    if PERSONAL.search(text):
        return selected, "personal_case"
    if len(named) > 1:
        return selected, "scope_conflict" if selected != "all" else None
    inferred = set(named)
    if not inferred:
        if PROSTATE.search(text):
            inferred.add("PI-RADS")
        if BREAST.search(text):
            inferred.add("BI-RADS")
    if len(inferred) == 1:
        system = next(iter(inferred))
        return system, "scope_conflict" if selected not in {system, "all"} else None
    if selected == "all" and (inferred or re.search(r"\b(?:lesion|t2|rm|mri|categoria)\b", text)):
        return selected, "scope_unclear"
    return selected, None


SCOPE_MESSAGES = {
    "follow_up_unclear": "¿Qué pregunta o hallazgo quieres revisar en esa modalidad?",
    "personal_case": (
        "Con una descripción aislada no se puede determinar el tipo ni la categoría de una "
        "lesión. Si se trata de un estudio real, revisa el informe completo con el profesional "
        "que lo interpreta. Puedo explicar qué información contempla la guía en general."
    ),
    "scope_conflict": "La pregunta y el filtro no coinciden. Revisa las fuentes elegidas.",
    "scope_unclear": "¿Te refieres a próstata (PI-RADS) o a mama (BI-RADS)? Elige el sistema.",
    "modality_unclear": (
        "¿En qué modalidad quieres revisar el hallazgo: mamografía, ecografía, resonancia "
        "magnética o mamografía con contraste? Los descriptores dependen de la modalidad. "
        "También puedo explicar la diferencia entre describir el hallazgo y asignar "
        "una categoría final BI-RADS."
    ),
}
