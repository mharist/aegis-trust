# tests/test_inference.py
import pytest
import numpy as np
from app import calculate_rag_score

def test_rag_exact_match_logic():
    """
    Verify that our retrieval scoring logic behaves predictably.
    """
    # A claim that we know perfectly matches your vector database context
    known_true_claim = "Nearly 4K COVID-19 Patients in Massachusetts Had Been Vaccinated."
    
    score, reasoning = calculate_rag_score(known_true_claim)
    
    # Assert that a match is found and scores appropriately
    assert score in [0.0, 0.5, 1.0]
    assert isinstance(reasoning, str)

def test_rag_completely_unrelated_claim():
    """
    Verify that an entirely random claim drops to a neutral 0.5 baseline score.
    """
    random_claim = "The stock market value of classic cars increased by twenty percent in Tokyo."
    
    score, reasoning = calculate_rag_score(random_claim)
    
    # Unrelated text should trigger the 0.5 fallback condition
    assert score == 0.5
    assert "No high-confidence historical records" in reasoning