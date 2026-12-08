# Sankranthi / Pongal 2027 South India Market & Sentiment Analysis Pipeline
---
A comprehensive, AI-driven market intelligence, agricultural economics, and cultural sentiment analysis script powered by LangChain and Google's Gemini API (gemini-3.5-flash-lite) with Google Search grounding capabilities.

---
## Table of Contents
---
1. [Project Overview](#1-project-overview)
2. [Architecture & Code Breakdown](#2-architecture--code-breakdown)
3. [Prompt Engineering & Analytical Framework (Tasks 1–10)](#3-prompt-engineering--analytical-framework-tasks-1-10)
4. [Prerequisites & Installation](#4-prerequisites--installation)
5. [Configuration](#5-configuration)
6. [Usage & Execution](#6-usage--execution)
7. [Important Implementation Notes](#7-important-implementation-notes)
8. [Output Specification](#8-output-specification)
9. [Troubleshooting](#9-troubleshooting)
    
---
# 1. Project Overview
---
This project executes a deep-dive, multi-disciplinary research pipeline designed to evaluate cultural, business, consumer, tourism, and agricultural harvesting sentiment ahead of the Sankranthi / Pongal 2027 festival season (approximately January 14–17, 2027, covering the research window of December 2026 – January 2027).

The analysis spans five major South Indian states:

Andhra Pradesh (Bhogi, Sankranti, Kanuma, Mukkanuma)
Telangana (Bhogi, Sankranti, Kanuma, Mukkanuma)
Tamil Nadu (Bhogi, Thai Pongal, Mattu Pongal, Kaanum Pongal)
Kerala (Makaravilakku, Sabarimala pilgrimage activity, and local seasonal observances)
Karnataka (Makara Sankranti, Suggi, and Ellu-Bella traditions)
Rather than generating generic summaries, the system enforces strict data validation rules, source provenance, non-fabrication policies, and machine-readable JSON output schemas suitable for downstream data ingestion, dashboards, or automated reporting.

---
# 2. Architecture & Code Breakdown
---
The script is built cleanly using Python, python-dotenv, and langchain-google-genai. Below is a line-by-line architectural explanation of how the script operates

# A. Environment & Dependencies Initialization


```
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
```

- **`load_dotenv()`**: Reads environment variables from a local `.env` file into `os.environ`, ensuring sensitive API keys are never hardcoded in source control.

# B. LLM Client Configuration

```
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    max_output_tokens=65536,
    max_retries=2,
)
```

- **`model="gemini-3.5-flash-lite"`**: Selects a fast, cost-efficient Gemini model capable of processing complex multi-step instructions and large context windows.

- **`max_output_tokens=65536`**: Maximizes the output token limit so the model can return exhaustive, multi-state JSON payloads without truncating mid-response.

- **`max_retries=2`**: Automatically retries transient network or rate-limit API errors up to two times.

# C. Search Grounding Binding

```
llm_with_search = llm.bind_tools([{"google_search": {}}])
```

- **Google Search integration:** Binds Google Search as a native tool to the LangChain model wrapper. This allows the model to query live web data to verify regional festival dates, AGMARKNET/e-NAM mandi commodity prices, IMD weather reports, and regional news URLs rather than relying solely on static pre-training knowledge.

### D. Invocation & Telemetry Output

```python
response = llm.invoke("""...""")

print("Type of response :", type(response).__name__)  # AIMessage
print("Answer           :", response.content)
print("Token usage      :", response.usage_metadata)
```

- - **` Executes the prompt and prints`**:
  1. The LangChain message object type (`AIMessage`).
  2. The raw response payload (`response.content`).
  3. Detailed token accounting (`response.usage_metadata`) for cost and performance monitoring.
---
# 3. Prompt Engineering & Analytical Framework (Tasks 1–10)
---
The core intelligence of this repository resides in its structured, 10-task system prompt, which assigns the LLM four simultaneous expert personas:
     
  - **Senior South Indian Market Research Analyst**
  - **Cultural Intelligence Analyst**
  - **Agricultural Economist**
  - **Business Sentiment Analyst**

# Breakdown of the 10 Analytical Tasks:
 
| **Task** | **Module Name** | **Detailed Responsibilities** |
|---|---|---|
| **Task 1** | **Business Region Identification** | Maps Metro cities, Tier 2/3 commercial hubs, agricultural districts, trading centres, and pilgrimage/tourism zones across all 5 states, mapping relevant sectors per region without assuming uniform relevance. |
| **Task 2** | **Reliable Data Sourcing** | Categorizes sources into **Official** (AGMARKNET, e-NAM, IMD, State Portals), **Business** (ET, BusinessLine, RAI), **Regional News** (Eenadu, Sakshi, Dinamalar, Mathrubhumi, Prajavani, etc.), and **Digital Sentiment** (Google Trends, public reviews). Enforces URL, publication date, and retrieval date tracking. |
| **Task 3** | **Cultural Sentiment Analysis** | Evaluates local traditions (Rangoli/Kolam, Bhogi, cattle traditions, fairs, pilgrimages) while explicitly accounting for regional nuances, such as separating Kerala's Makaravilakku/Sabarimala dynamics from Tamil Nadu's Pongal. |
| **Task 4** | **Business & Consumer Sentiment** | Evaluates 10 commercial sectors (Retail, Textiles, Electronics, FMCG, Sweets, Commodities, Hospitality, Logistics, Dairy/Poultry, Entertainment) based on actual reported figures rather than general holiday enthusiasm. |
| **Task 5** | **Harvesting & Agricultural Sentiment** | Tracks Paddy, Sugarcane, Maize, Groundnut, Sesame, Jaggery, Pulses, Coconut, and Horticulture. Strictly separates *actual harvesting*, *expected yield*, *mandi arrivals*, *MSP/wholesale prices*, and *farmer sentiment*. |
| **Task 6** | **Dual-Metric Sentiment Scoring** | Assigns a **Sentiment Score** (`-1.00` to `+1.00`, plus `Mixed` or `Insufficient Evidence`) and an independent **Confidence Score** (`0` to `100`) across 5 dimensions: Cultural, Business, Consumer, Agricultural, and Tourism. |
| **Task 7** | **Historical Benchmarking** | Compares 2027 indicators against **2026** and **2025** festival metrics (retail spend, arrivals, prices, tourism), explicitly flagging unavailable historical data rather than fabricating growth rates. |
| **Task 8** | **3-Level Regional Consolidation** | Aggregates insights at **Level 1 (State)**, **Level 2 (District/City/Region)**, and **Level 3 (Sector)**, highlighting top opportunities and systemic risks. |
| **Task 9** | **Data Quality & Validation Rules** | Enforces 12 strict guardrails: `null` for missing numbers, ISO 8601 dates, multi-source verification, deduplication of syndicated articles, and clear separation of facts vs. forecasts. |
| **Task 10** | **Final JSON & Analyst Summary** | Outputs schema-valid, UTF-8 machine-readable JSON alongside an executive conclusion answering 7 strategic questions across South India. |

---
# 4. Prerequisites & Installation
--- 
### System Requirements

- **Python:** Version `3.9` or higher
- **API Access:** A valid Google Gemini API key from [Google AI Studio](https://aistudio.google.com/)

 
### Step-by-Step Installation

#### 1. Clone the Repository

```bash
git clone https://github.com/Raghavendrayenagandula/task-1.git
cd task-1
```

#### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

#### 3. Install Required Dependencies

```bash
pip install python-dotenv langchain-google-genai
```

---

## 5. Configuration
---
Create a `.env` file in the root directory of the project and add your Google Gemini API key:

```env
GOOGLE_API_KEY=your_actual_google_gemini_api_key_here
```

> **Security Warning:** Add `.env` to your `.gitignore` file so your API key is never committed to GitHub.

Create or update `.gitignore` with:

```gitignore
.env
venv/
__pycache__/
```

---

## 6. Usage & Execution
---
Run the Python script from your terminal:

```bash
python simple_tut.py
```

### Saving Output Directly to a JSON File

To save `response.content` directly to a JSON file:

```python
with open(
    "sankranthi_pongal_2027_analysis.json",
    "w",
    encoding="utf-8"
) as f:
    f.write(response.content)
```

**Note:** This saves the response text as-is. Ensure it contains valid JSON before treating it as a validated JSON file.

---

## 7. Important Implementation Notes
---
### Activating Google Search Grounding

The code uses two LLM objects:

1. `llm`: The base `ChatGoogleGenerativeAI` instance.
2. `llm_with_search`: The search-enabled instance configured with a Google Search tool.

```python
llm_with_search = llm.bind_tools([{"google_search": {}}])
```

If the configured integration supports this tool-binding format, change the invocation from:

```python
response = llm.invoke("""...""")
```

to:

```python
response = llm_with_search.invoke("""...""")
```

This requests the model through the search-enabled wrapper. Verify that the installed integration and selected Gemini model support Google Search grounding; tool binding alone does not guarantee that search results or citations will be returned.

### Handling Tool Call Responses

Inspect the response and any available tool-call or grounding metadata:

```python
print("Response type:", type(response).__name__)
print("Answer:", response.content)
print("Tool calls:", response.tool_calls)
print("Token usage:", response.usage_metadata)
```

The exact response structure depends on the installed `langchain-google-genai` version and the model's supported features.

---
## 8. Output Specification
---
Upon completion, the console displays the following information.

### 1. Response Type

```text
Type of response : AIMessage
```

### 2. Answer

The generated JSON should follow the requirements defined in the prompt:

- **Dates:** ISO 8601 format (`YYYY-MM-DD`).
- **Sentiment Scores:** Numeric values from `-1.00` to `1.00`, with documented handling for `Mixed` or `Insufficient Evidence`.
- **Confidence Scores:** Integers from `0` to `100`.
- **Missing Data:** Use JSON `null` rather than fabricated values.
- **Source Provenance:** Include source URLs, publication dates, and retrieval dates where available.

### 3. Token Usage

```text
Token usage : {
    'input_tokens': ...,
    'output_tokens': ...,
    'total_tokens': ...
}
```

The actual metadata fields may vary by integration version. Output length is also limited by the selected model and its supported token limits.

---

## 9. Troubleshooting

---
- **`DefaultCredentialsError` or `API_KEY_INVALID`:** Verify that `.env` is in the project directory, that `load_dotenv()` runs before the API call, and that `GOOGLE_API_KEY` contains a valid key.
- **Model Not Found (`404`):** Check the model identifier against the current Gemini API documentation and confirm that the model is available to your account.
- **JSON Parsing Errors:** The model may return explanatory text or Markdown fences instead of pure JSON. Use structured output or validate the response before parsing it with `json.loads()`.
- **Google Search Not Working:** Verify that your model and installed `langchain-google-genai` version support the Google Search grounding configuration you are using.



     


  
