from fastapi import APIRouter, HTTPException
import schemas
from crew import process_feature_request, FEATURE_REQUESTS

router = APIRouter()


@router.get("/feature-requests", response_model=list[schemas.FeatureRequestItem])
def get_feature_requests():
    """
    Returns the list of available feature requests.
    The frontend uses this to display the feature request cards.
    """
    result = []
    for ticket_id, feat in FEATURE_REQUESTS.items():
        result.append({
            "ticket_id": ticket_id,
            "title": feat["title"],
            "description": feat["description"],
            "language": feat["language"],
            "priority": feat["priority"],
        })
    return result


@router.post("/process-feature/{ticket_id}")
async def process_feature(ticket_id: str):
    """
    Process a feature request with the CrewAI crew.

    This endpoint:
    1. Receives a ticket_id from the frontend.
    2. Runs the CrewAI pipeline (Architect → Coder → Reviewer → Tester).
    3. Returns the structured results as JSON.

    Note: This takes a few minutes because the CrewAI pipeline
    runs 4 agents sequentially, each making LLM calls.
    """
    if ticket_id not in FEATURE_REQUESTS:
        raise HTTPException(
            status_code=404,
            detail=f"Feature request '{ticket_id}' not found."
        )

    return process_feature_request(ticket_id)
