
import pytest
from fastapi.testclient import TestClient

from app.main import app


class MockPredictor:
    """Mock ML predictor for backend API tests."""

    def predict(self, text):
        return {
            "predicted_queue": "Technical Support",
            "confidence": 0.92,
            "top_predictions": [
                {
                    "queue": "Technical Support",
                    "confidence": 0.92,
                },
                {
                    "queue": "IT Support",
                    "confidence": 0.08,
                },
            ],
            "model_version": "test-model-v1",
            "inference_latency_ms": 5.0,
        }


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Create an isolated test client with a mock predictor."""

    # Configure an isolated SQLite database
    db_path = tmp_path / "test_ticketrouter.db"
    monkeypatch.setenv("TICKETROUTER_DB", str(db_path))

    # Initialize the test database
    from app.database import init_db
    init_db()

    # Replace the real predictor BEFORE FastAPI startup
    monkeypatch.setattr(
        "app.main.TicketPredictor",
        MockPredictor,
    )

    # Start the FastAPI test client
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    """Test backend health endpoint."""

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_create_ticket(client):
    """Test ticket creation."""

    payload = {
        "subject": "Unable to access account",
        "description": "I cannot log in to my account.",
        "customer_name": "Test User",
        "customer_email": "test@example.com",
        "priority": "High",
    }

    response = client.post(
        "/api/tickets",
        json=payload,
    )

    assert response.status_code == 201

    data = response.json()

    assert data["ticket_number"].startswith("TKT-")
    assert data["predicted_queue"] == "Technical Support"
    assert data["assigned_queue"] == "Technical Support"
    assert data["needs_review"] is False


def test_get_ticket(client):
    """Test retrieving a ticket by ID."""

    payload = {
        "subject": "Payment failure",
        "description": "My payment was not processed.",
        "customer_name": "Test User",
        "customer_email": "test@example.com",
    }

    created = client.post(
        "/api/tickets",
        json=payload,
    )

    assert created.status_code == 201

    ticket_id = created.json()["id"]

    response = client.get(
        f"/api/tickets/{ticket_id}"
    )

    assert response.status_code == 200
    assert response.json()["id"] == ticket_id


def test_list_tickets(client):
    """Test listing all tickets."""

    payload = {
        "subject": "Network issue",
        "description": "Internet connection is not working.",
        "customer_name": "Test User",
        "customer_email": "test@example.com",
    }

    created = client.post(
        "/api/tickets",
        json=payload,
    )

    assert created.status_code == 201

    response = client.get("/api/tickets")

    assert response.status_code == 200

    data = response.json()

    assert data["count"] == 1
    assert len(data["tickets"]) == 1


def test_invalid_priority(client):
    """Test rejection of an invalid ticket priority."""

    payload = {
        "subject": "Account issue",
        "description": "Unable to access my account.",
        "customer_name": "Test User",
        "customer_email": "test@example.com",
        "priority": "Critical",
    }

    response = client.post(
        "/api/tickets",
        json=payload,
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid priority"


def test_missing_ticket(client):
    """Test retrieving a ticket that does not exist."""

    response = client.get("/api/tickets/99999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Ticket not found"
