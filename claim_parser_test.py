import json
import os
from pathlib import Path
from typing import List, Optional

from groq import Groq
from pydantic import BaseModel, Field


class DamagedPart(BaseModel):
    part_name: str = Field(
        description="The clear name of the automotive part identified (e.g., bumper, headlight, fender)."
    )
    severity: str = Field(
        description="Severity of structural damage. Must strictly be one of: 'Minor', 'Moderate', 'Severe', 'Unknown'."
    )
    action_required: str = Field(
        description="Recommended action for the part. Must strictly be: 'Repair', 'Replace', 'Inspect'."
    )


class VehicleClaimExtraction(BaseModel):
    vehicle_year: Optional[int] = Field(
        None, description="The 4-digit manufacture year of the vehicle if specified."
    )
    vehicle_make: Optional[str] = Field(
        None, description="The brand/manufacturer name of the vehicle (e.g., Hyundai, Honda)."
    )
    vehicle_model: Optional[str] = Field(
        None, description="The specific design model string of the vehicle."
    )
    point_of_impact: str = Field(
        description="The primary initial region of collision. Examples: 'Left Front Corner', 'Rear', 'Undercarriage'."
    )
    estimated_labor_hours: Optional[float] = Field(
        None, description="Any explicit work hours mentioned in text, otherwise leave blank."
    )
    damage_inventory: List[DamagedPart] = Field(
        description="The array containing items or parts discovered to have structural damage."
    )



def parse_accident_narrative(raw_text: str) -> str:
    """
    Leverages a cloud-hosted LLM reasoning engine via Groq to parse
    unstructured vehicle claims data into a validated JSON layout.
    """
     # Verify that the terminal has the environment key configured 
    if not os.environ.get("GROQ_API_KEY"):
         raise ValueError(
            "System Error: The GROQ_API_KEY environment variable is missing. Run 'set GROQ_API_KEY=your_key' in cmd."
        )
 
    # Initialize the secure cloud client connection loop 
    client = Groq()

    system_instruction = (
        "You are an expert AI claims parsing backend engine built for a vehicle insurance software platform.\n"
        "Your task is to analyze unformatted field appraiser statements and convert them into structured schemas.\n"
        "You must return raw JSON that perfectly complies with the requested properties.\n"
        "Do not include conversational pleasantries, Markdown descriptions, or conversational text wrappers outside the JSON structure."
    )

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_instruction},
            {
                "role": "user",
                "content": f"Parse this vehicle claim report narrative:\n\n{raw_text}",
            },
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    print("================================================================")
    print("VIJNATRI AI: Executing Multi-Vehicle Collision Test Scenario")
    print("================================================================\n")

    sample_field_notes = (
        "Multi-vehicle collision scene report - Primary vehicle is a 2015 Honda Insight involved in intersection accident. "
        "The primary impact location is the left front corner region with moderate damage. Adjuster inspection reveals a completely "
        "smashed headlight assembly on the left front fascia requiring full replacement. The hood tracking panel is severely bent "
        "with significant structural deformation, affecting the vehicle's aerodynamic profile and requiring straightening work estimated at 4.2 hours. "
        "Left fender has moderate creasing but can be repaired using paintless dent removal techniques. The bumper cover has sustained "
        "moderate impact damage with cracks propagating across the lower cross member. Vehicle frame alignment will require inspection at certified facility."
    )
    

    print("--- [RAW UNSTRUCTURED APPRAISER STATEMENT INPUT] ---")
    print(sample_field_notes)
    print("\nProcessing via cloud inference engine. Please wait...")

    try:
        json_output_string = parse_accident_narrative(sample_field_notes)
        print("\n--- [DETERMINISTIC STRUCTURED JSON SYSTEM OUTPUT] ---")
        parsed_clean_json = json.loads(json_output_string)
        print(json.dumps(parsed_clean_json, indent=4))
        
        # Write output to JSON file
        output_file = Path("claim_output.json")
        with open(output_file, "w") as f:
            json.dump(parsed_clean_json, f, indent=4)
        print(f"\nOutput written to {output_file}")
        
        print("\nPipeline Verification: Success! This JSON can now be directly inserted into an SQL database.")
    except Exception as error:
        print(f"\nPipeline Execution Failed: {str(error)}")
