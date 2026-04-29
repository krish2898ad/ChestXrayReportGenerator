def generate_report(client,data):
    reports = data["reports"]
    keywords = data["keywords"]
    disagreement = data["disagreement"]

    prompt = f"""
You are an expert radiologist.

Generate a structured chest X-ray report using ONLY consistent findings.

Key findings: {keywords}

If disagreement exists, mention uncertainty.

Format:

FINDINGS:
...

IMPRESSION:
...

"""

    for r in reports:
        prompt += f"\n{r}\n"

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text

def chat_with_report(client,report, question):
    prompt = f"""
You are a radiologist assistant.

Report:
{report}

Answer this question:
{question}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text
