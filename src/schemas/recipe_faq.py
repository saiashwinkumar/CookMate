"""Structured output for the offline recipe FAQ pipeline."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=8, max_length=240)]
Category = Literal['substitution', 'technique', 'simplification', 'troubleshooting', 'doneness', 'preparation_storage']
Phase = Literal['overview', 'customization', 'cooking', 'completion']
EvidenceType = Literal['source_recipe', 'culinary_knowledge', 'comparable_recipe']
Score = Annotated[int, Field(ge=0, le=100)]


class Candidate(BaseModel):
    question: Question
    category: Category
    relevant_step_ids: list[int] = Field(max_length=12)
    relevant_ingredients: list[str] = Field(max_length=12)
    display_phase: Phase


class Candidates(BaseModel):
    questions: list[Candidate] = Field(max_length=20)


class DraftAnswer(BaseModel):
    id: int
    answer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=10, max_length=1500)]
    evidence_ids: list[str] = Field(min_length=1, max_length=5)
    inferred: bool


class DraftAnswers(BaseModel):
    answers: list[DraftAnswer] = Field(max_length=20)


class Verdict(BaseModel):
    id: int
    usefulness: Score
    correctness: Score
    evidence: Score
    relevance: Score
    clarity: Score
    safety: Literal['pass', 'hazard']
    support: Literal['grounded', 'insufficient']
    reason: str

    @property
    def score(self) -> float:
        return (25 * self.usefulness + 25 * self.correctness + 20 * self.evidence
                + 15 * self.relevance + 15 * self.clarity) / 100


class Verdicts(BaseModel):
    reviews: list[Verdict] = Field(max_length=20)
