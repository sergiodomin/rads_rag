import json

import pytest

from radiology_rag.agents import local
from radiology_rag.agents.local import AgentService
from radiology_rag.agents.scope import (
    breast_modality_scope,
    documentary_scope,
    source_matches_modality,
    source_mentions_calcification,
)
from radiology_rag.evaluation.claim_support import CASES, judge_claim
from radiology_rag.retrieval.hybrid import colorectal_search_terms


def test_personal_case_stops_before_backend_creation():
    result = AgentService(None).respond({"message":
        "Tengo una lesión que me brilla mucho en T2 en la zona periférica. ¿De qué tipo es?"})
    assert result["termination_reason"] == "personal_case"
    assert result["metrics"]["llm_calls"] == 0
    assert not result["sources"]


def test_colorectal_hints_match_spanish_polyp_terminology():
    question = ("Pólipos colorrectales grandes, adenoma serrado tradicional "
                "sin displasia convencional")
    assert colorectal_search_terms(question) == [
        "large colorectal polyps", "colorectal polyps",
        "traditional serrated adenoma", "conventional dysplasia",
    ]


@pytest.mark.parametrize(("question", "selected", "expected"), [
    ("¿Qué dice PI-RADS v2.1 sobre 1,5 T y 3 T?", "all", ("PI-RADS", None)),
    ("¿Qué secuencia domina en la zona periférica?", "all", ("PI-RADS", None)),
    ("¿Qué indica una lesión brillante en T2?", "all", ("all", "scope_unclear")),
    ("Compara PI-RADS y BI-RADS", "all", ("all", None)),
    ("¿Qué describe BI-RADS?", "PI-RADS", ("BI-RADS", "scope_conflict")),
    ("¿Qué cambió en los pólipos de colon según la OMS?", "all", ("WHO-DIGESTIVE", None)),
    ("¿Qué sección trata los pólipos colorrectales grandes?", "all", ("WHO-DIGESTIVE", None)),
    ("What changed for serrated polyps?", "all", ("WHO-DIGESTIVE", None)),
    ("¿Qué dice la OMS digestiva?", "BI-RADS", ("WHO-DIGESTIVE", "scope_conflict")),
])
def test_documentary_scope(question, selected, expected):
    assert documentary_scope(question, selected) == expected


@pytest.mark.parametrize("question", [
    "¿Qué tengo que valorar a la hora de clasificar una lesión de mama?",
    "tengo una duda sobre cómo clasificar una calcificación de mama",
])
def test_breast_classification_asks_for_modality_before_creating_backend(question):
    result = AgentService(None).respond({"message": question})
    assert result["termination_reason"] == "modality_unclear"
    assert result["trace"]["system_filter"] == "BI-RADS"
    assert result["metrics"]["llm_calls"] == 0


@pytest.mark.parametrize(("question", "modality"), [
    ("Descriptores en mamografía", "Mamografía"),
    ("Descriptores en ecografía", "Ecografía"),
    ("Descriptores en MRI", "Resonancia magnética"),
    ("Descriptores en mamografía con contraste", "CEM"),
])
def test_single_breast_modality(question, modality):
    assert breast_modality_scope(question) == (modality, None)


def test_explicit_multi_modality_question_does_not_prompt_for_clarification():
    question = "¿Cómo describen un hallazgo en mamografía y ecografía?"
    assert breast_modality_scope(question) == (None, None)


def test_agent_modality_followups_keep_the_user_topic(monkeypatch):
    class Runner:
        def __init__(self, backend, **kwargs):
            self.modality = backend

        def run(self, question, *, system, version):
            assert system == "BI-RADS"
            assert topic in question
            assert self.modality in question
            assert "echogenic rind" not in question
            return {"trace": {}, "question": question, "modality": self.modality}

    topic = "tengo una duda sobre cómo clasificar una calcificación de mama"
    monkeypatch.setattr(local, "AgentRunner", Runner)
    monkeypatch.setattr(
        local, "LocalAgentBackend", lambda *args, breast_modality, **kwargs: breast_modality,
    )
    history = [{"role": "user", "content": topic}]
    for message, expected in [
        ("ecografía", "Ecografía"),
        ("ok, y en rm?", "Resonancia magnética"),
        ("la pregunta que te hice antes, pero para rm", "Resonancia magnética"),
    ]:
        result = AgentService(None).respond({"message": message, "history": history})
        assert result["modality"] == expected
        assert result["trace"]["follow_up_question"] == result["question"]
        history.extend([{"role": "user", "content": message},
                        {"role": "assistant", "content": "echogenic rind"}])
        history = history[-6:]


def test_agent_followup_respects_new_topic_and_personal_case_guard():
    agent = AgentService(None)
    assert agent.respond({"message": "ecografía"})["termination_reason"] == "follow_up_unclear"
    history = [{"role": "user", "content": "Tengo una lesión en la mama"}]
    assert agent.respond({"message": "¿y en RM?", "history": history})[
        "termination_reason"] == "personal_case"
    history.append({"role": "user", "content": "¿Qué dice PI-RADS sobre la próstata?"})
    assert agent.respond({"message": "¿y en RM?", "history": history})[
        "termination_reason"] == "follow_up_unclear"


def test_modality_uses_section_or_table_heading_instead_of_mention_in_body():
    section = {"section_paths": [["4. Mammography"]], "text": "See also ultrasound."}
    table = {"section_paths": [["Tables and figures"]], "table_row": 3,
             "text": "Table 3: Ultrasound Lexicon\nCompare findings on mammography."}
    assert source_matches_modality(section, "Mamografía")
    assert not source_matches_modality(section, "Ecografía")
    assert source_matches_modality(table, "Ecografía")
    assert not source_matches_modality(table, "Mamografía")


def test_calcification_filter_checks_content_and_ignores_shared_table_notes():
    row = {"table_row": 4, "table_cells": ["Round", "Present"],
           "text": "Table 3: Ultrasound Lexicon\nSubsection: Mass Descriptors\n"
                   "Notes: See microcalcifications in another table."}
    assert not source_mentions_calcification(row)
    assert source_mentions_calcification({**row, "table_cells": ["Microcalcifications"]})
    assert source_mentions_calcification({"text": "Se mencionan las microcalcificaciones."})


def test_judge_requires_verifiable_quote_and_id():
    def fake(messages, schema):
        assert "expected" not in json.loads(messages[-1]["content"])
        return json.dumps({"verdict": "supported", "source_id": "S1", "quote": "made up"})
    with pytest.raises(ValueError, match="quote"):
        judge_claim(fake, CASES[0])
