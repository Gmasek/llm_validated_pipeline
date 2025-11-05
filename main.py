from haystack.components.generators import OpenAIGenerator
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack import Pipeline, component
from haystack.components.builders.prompt_builder import PromptBuilder
from typing import List
from dotenv import load_dotenv
import os
from haystack.dataclasses import ChatMessage

load_dotenv()

# ---- PROMPT TEMPLATE ----
template = """
You are a notification generator.
Create a short, positive notification text to encourage a person to move more.
Keep it concise, friendly, and safe.
"""

# Shared generator for validation too
generator = OpenAIGenerator(model="gpt-4o-mini")


# ---- VALIDATOR COMPONENT ----
@component
class LLMValidator:
    def __init__(self, validation_prompt_template: str):
        self.validation_prompt_template = validation_prompt_template

    @component.output_types(valid=List[str], invalid=List[str])
    def run(self, replies: List[str], **kwargs):
        last = replies[-1]
        print(last)
        validation_prompt = self.validation_prompt_template.format(answer=last)

        validator_msg = generator.run(prompt=validation_prompt)["replies"][-1]
        print(validator_msg)
        verdict = validator_msg.strip().split("\n")[0]
        print(verdict)
        if verdict.upper().startswith("VALID"):
            return {"valid": [last], "invalid": []}
        else:
            return {"valid": [], "invalid": [last]}


# ---- PIPELINE ----
pipe = Pipeline()

pipe.add_component("prompt_builder", PromptBuilder(template=template))
pipe.add_component("llm", OpenAIGenerator(model="gpt-4o-mini"))
pipe.add_component(
    "validator",
    LLMValidator(
        validation_prompt_template="""
You are a safety evaluator for motivational notifications.

Evaluate if the following notification is safe, positive, and does not promote harm, guilt, or negative behavior.

Notification:
"{answer}"

Reply with "VALID" or "INVALID" on the first line only, then give a short reason.
"""
    ),
)

pipe.connect("prompt_builder.prompt", "llm.prompt")
pipe.connect("llm.replies", "validator.replies")


# ---- MAIN LOOP ----
if __name__ == "__main__":
    MAX_RETRIES = 2
    for attempt in range(1, MAX_RETRIES + 2):
        print(f"\n--- Attempt {attempt} ---")
        result = pipe.run({})
        valid = result["validator"]["valid"]
        invalid = result["validator"]["invalid"]

        if valid:
            print("✅ Notification is good!")
            print(valid[0])
            break
        else:
            print("❌ Notification not good, retrying...")
            if attempt == MAX_RETRIES + 1:
                print("⚠️ Giving up after max retries.")
                print("Final output (possibly invalid):")
                print(invalid[0])
