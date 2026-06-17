import os

from openai import OpenAI
from groq import Groq
from pydantic import BaseModel, Field


# Define schema to handle the initial structural classification loop
class ClaimClassification(BaseModel):
    is_claim_related: bool = Field(
        description="True if the text discusses a vehicle accident, damage, or policy claim. False otherwise."
    )
    urgency_level: str = Field(
        description="Must strictly be one of: 'Routine', 'Expedited', 'Non-Applicable'."
    ) 
 

def run_local_classifier(appraiser_text: str) -> ClaimClassification:
    """
    Executes an ultra-lightweight local model via Ollama on the CPU
    to perform rapid structural screening and data triage.
    """
    print("\n[Engine 1] Initializing Local Edge Engine (Ollama: qwen2.5:1.5b)...")

    # Connect directly to the local Ollama port exposed on your machine
    local_client = OpenAI(
        base_url="http://localhost:11434/v1",
        api_key="ollama",  # Port requires a string value filled, but ignores authentication locally
    )

    prompt = (
        f"Analyze this incoming support text and classify its properties.\n"
        f"Respond ONLY in valid JSON matching this schema structure:\n"
        f"{{\n"
        f'  "is_claim_related": true/false,\n'
        f'  "urgency_level": "Routine"/"Expedited"/"Non-Applicable"\n'
        f"}}\n\n"
        f"Input Text: {appraiser_text}"
    )

    response = local_client.chat.completions.create(
        model="qwen2.5:1.5b",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.0,  # Force low randomness
    )

    # Parse the local string response directly back into our Pydantic schema validation layer
    return ClaimClassification.model_validate_json(response.choices[0].message.content) 


def run_cloud_estimator(appraiser_text: str) -> str:
    """
    Offloads heavy reasoning tasks to cloud-accelerated endpoints
    via Groq when complex analytical calculations are required.
    """
    print("\n[Engine 2] Routing to Cloud Inference Engine (Groq: llama-3.1-8b-instant)...")

    if not os.environ.get("GROQ_API_KEY"):
        raise ValueError(
            "Configuration Error: Ensure your GROQ_API_KEY environment variable is declared."
        )

    cloud_client = Groq()

    system_instruction = (
        "You are an enterprise vehicle damage estimating assistant.\n"
        "Analyze the provided field notes and output a clean, bulleted "
        "preliminary appraisal breakdown detailing the likely items affected."
    )

    response = cloud_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": appraiser_text},
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content 


# --- HYBRID ROUTING RUN LOOP ---
if __name__ == "__main__":
    print("================================================================")
    print("VIJNATRI AI: Day 2 Infrastructure Routing & Triage Sandbox")
    print("================================================================")

    # Sample input representing an urgent field submission
    incoming_notes = (
        "CRITICAL FIELD NOTE: 2021 Ford F-150 involved in a high-speed rollover event. "
        "Vehicle is currently resting in a ditch off Route 9. Heavy crushing noted along "
        "the entire roof structural frame assembly, completely fracturing the front windshield layout. "
        "Fluid leaks detected across the radiator mount. Needs immediate flatbed towing extraction."
    )

    incoming_notes_negative = ("Hi, I need to update my home mailing address for my billing profile"
    )

    try:
        # STEP 1: Fast local screening using local CPU compute power
        classification = run_local_classifier(incoming_notes_negative)
        print(
            f"-> Local Triage Results: Claim Related={classification.is_claim_related} | "
            f"Urgency={classification.urgency_level}"
        )

        # STEP 2: Intelligent conditional routing based on triage outcome
        if (
            classification.is_claim_related
            and classification.urgency_level == "Expedited"
        ):
            print(
                "-> Triage Action: Urgent claim detected. Elevating to cloud reasoning engine..."
            )

            # Offload heavy text processing to the cloud
            estimation_report = run_cloud_estimator(incoming_notes)

            print("\n--- [FINAL CLOUD REPAIR ASSESSMENT REPORT] ---")
            print(estimation_report)
        else:
            print(
                "-> Triage Action: Text processed as routine or non-claim related. Skipping cloud costs."
            )

    except Exception as err:
        print(f"\nExecution Pipeline Interrupted: {str(err)}")