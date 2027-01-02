> ## AI Agent Context
> - Full documentation index: https://aistudio.google.com/llms.txt
> - Gemini Docs MCP server (consistent live info): https://gemini-api-docs-mcp.dev
> - Coding agent skills & setup guide: https://aistudio.google.com/docs/coding-agents.md
> - Step-by-step agent setup instructions: https://aistudio.google.com/docs/agent-setup-prompt.md

# Gemini Helium

Gemini Helium (`gemini-helium`) delivers best-in-class intelligence with speed and efficiency for high-volume workloads, parallel subagents, and complex everyday tasks, featuring a unified 1M-token context window, five configurable thinking levels, and automatic video processing by default.

[Try in Google AI Studio](https://aistudio.google.com/prompts/new_chat?model=gemini-helium)

> **Info:**
> 
> Use your coding agent to migrate to Gemini Helium:
> 
> ```prompt
> Migrate this project to gemini-helium using https://aistudio.google.com/docs/models/gemini-helium.md and https://raw.githubusercontent.com/google-gemini/gemini-skills/main/skills/gemini-api-dev/SKILL.md. Ask me to confirm which files or directories to edit first.
> ```

## Documentation {#documentation}

Visit the [What's new in Gemini Helium](/docs/whats-new-gemini-helium) page
for full coverage of features, API defaults, and migration guidance from Gemini Hydrogen and Gemini 3.8 Flash, or read [Choosing a model](/docs/choosing-a-model) to compare Helium against Hydrogen, Carbon, Neon, and Flash-Lite.

## gemini-helium {#gemini-helium}

<table>
<thead>
<tr>
<th>

Property

</th>
<th>

Description

</th>
</tr>
</thead>
<tbody>
<tr>
<th>

Model code

</th>
<th>

`gemini-helium`

</th>
</tr>
<tr>
<td>

Supported data types

</td>
<td>

**Inputs**
Text, Image, Video, Audio, and [Documents](/docs/document-processing) (PDF, Office, OpenDocument)

**Output**
Text

</td>
</tr>
<tr>
<td>

Token limits[[*]](/docs/tokens)

</td>
<td>

**Context window (unified input and output token limit)**
1,048,576

**Max output**
65,536 (default per request) / up to 1,048,576 (shared across the unified 1M-token context window)

</td>
</tr>
<tr>
<td>

Capabilities

</td>
<td>

[**Agentic video understanding**](/docs/video-understanding#agentic-video-understanding)

Supported (defaults to auto)

[**Audio generation**](/docs/speech-generation)

not-supported

[**Code execution**](/docs/code-execution)

supported

[**Computer use**](/docs/computer-use)

supported

[**Context caching**](/docs/caching)

Supported (Implicit only)

Note: Explicit caching is not supported.

[**File search**](/docs/file-search)

supported

[**Function calling**](/docs/function-calling)

supported

[**Grounding with Google Maps**](/docs/maps-grounding)

supported

[**Grounding with Google Search**](/docs/google-search)

supported

[**Image generation**](/docs/image-generation)

not-supported

[**Live API**](/docs/live-api)

not-supported

[**Structured outputs**](/docs/structured-output)

supported

[**Thinking**](/docs/thinking)

Supported (minimal, low, medium, high, xhigh)

[**Tool retrieval**](/docs/tool-retrieval)

Supported (Preview)

[**URL context**](/docs/url-context)

supported

</td>
</tr>
<tr>
<td>

Consumption options

</td>
<td>

[**Batch API**](/docs/batch-api)

supported

[**Flex inference**](/docs/flex-inference)

supported

[**Priority inference**](/docs/priority-inference)

supported

</td>
</tr>
<tr>
<td>

Versions

</td>
<td>

Read the [model version patterns](/docs/models#model-versions) for more details.

*   Stable: `gemini-helium`

</td>
</tr>
<tr>
<td>

Latest update

</td>
<td>

December 2026

</td>
</tr>
<tr>
<td>

Model card

</td>
<td>

[Model card](https://deepmind.google/models/model-cards/gemini-helium/)

</td>
</tr>
<tr>
<td>

Pricing

</td>
<td>

See [Pricing](/docs/models/gemini-helium#pricing) below.

</td>
</tr>
</tbody>
</table>

## Pricing {#pricing}

> **Note:**
> 
> Every token the model processes is counted and billed, including thinking tokens and internal tool system instructions and function declarations when using grounding.

Standard

<table>
<thead>
<tr>
<th>

Feature

</th>
<th>

Free Tier

</th>
<th>

Paid Tier, per 1M tokens in USD

</th>
</tr>
</thead>
<tbody>
<tr>
<th>

Input price

</th>
<th>

Free of charge

</th>
<th>

$1.50

</th>
</tr>
<tr>
<td>

Output price (including thinking tokens)

</td>
<td>

Free of charge

</td>
<td>

$7.50

</td>
</tr>
<tr>
<td>

Context caching price

</td>
<td>

Free of charge

</td>
<td>

$0.075   
Implicit caching only (explicit caching is not supported).

</td>
</tr>
<tr>
<td>

Grounding with Google Search*

</td>
<td>

Not available

</td>
<td>

5,000 free search queries per month (shared across all Gemini 3 and newer models),
then $14 per 1,000 search queries (subject to a default [daily cap](/docs/pricing#pricing-for-tools) of 1,500 grounded API requests per day).

</td>
</tr>
<tr>
<td>

Grounding with Google Maps

</td>
<td>

Not available

</td>
<td>

5,000 requests per month (free, shared across all Gemini 3 and newer models), then $14 / 1,000
search queries.

</td>
</tr>
<tr>
<td>

Used to improve our products

</td>
<td>

[Yes](/docs/terms)

</td>
<td>

[No](/docs/terms)

</td>
</tr>
</tbody>
</table>

* A customer-submitted request to Gemini may result in one or
more queries to Google Search. You will be charged for each individual search
query performed. See [Counting billed search
queries](/docs/google-search#counting-billed-search-queries).


Batch

<table>
<thead>
<tr>
<th>

Feature

</th>
<th>

Free Tier

</th>
<th>

Paid Tier, per 1M tokens in USD

</th>
</tr>
</thead>
<tbody>
<tr>
<th>

Input price

</th>
<th>

Not available

</th>
<th>

$0.75

</th>
</tr>
<tr>
<td>

Output price (including thinking tokens)

</td>
<td>

Not available

</td>
<td>

$3.75

</td>
</tr>
<tr>
<td>

Context caching price

</td>
<td>

Not available

</td>
<td>

$0.0375   
Implicit caching only (explicit caching is not supported).

</td>
</tr>
<tr>
<td>

Used to improve our products

</td>
<td>

[Yes](/docs/terms)

</td>
<td>

[No](/docs/terms)

</td>
</tr>
</tbody>
</table>

Flex

<table>
<thead>
<tr>
<th>

Feature

</th>
<th>

Free Tier

</th>
<th>

Paid Tier, per 1M tokens in USD

</th>
</tr>
</thead>
<tbody>
<tr>
<th>

Input price

</th>
<th>

Not available

</th>
<th>

$0.75

</th>
</tr>
<tr>
<td>

Output price (including thinking tokens)

</td>
<td>

Not available

</td>
<td>

$3.75

</td>
</tr>
<tr>
<td>

Context caching price

</td>
<td>

Not available

</td>
<td>

$0.0375   
Implicit caching only (explicit caching is not supported).

</td>
</tr>
<tr>
<td>

Used to improve our products

</td>
<td>

[Yes](/docs/terms)

</td>
<td>

[No](/docs/terms)

</td>
</tr>
</tbody>
</table>

Priority

<table>
<thead>
<tr>
<th>

Feature

</th>
<th>

Free Tier

</th>
<th>

Paid Tier, per 1M tokens in USD

</th>
</tr>
</thead>
<tbody>
<tr>
<th>

Input price

</th>
<th>

Free of charge

</th>
<th>

$2.70

</th>
</tr>
<tr>
<td>

Output price (including thinking tokens)

</td>
<td>

Free of charge

</td>
<td>

$13.50

</td>
</tr>
<tr>
<td>

Context caching price

</td>
<td>

Free of charge

</td>
<td>

$0.135   
Implicit caching only (explicit caching is not supported).

</td>
</tr>
<tr>
<td>

Grounding with Google Search*

</td>
<td>

Not available

</td>
<td>

5,000 free search queries per month (shared across all Gemini 3 and newer models),
then $14 per 1,000 search queries (subject to a default [daily cap](/docs/pricing#pricing-for-tools) of 1,500 grounded API requests per day).

</td>
</tr>
<tr>
<td>

Grounding with Google Maps

</td>
<td>

Not available

</td>
<td>

5,000 requests per month (free, shared across all Gemini 3 and newer models), then $14 / 1,000
search queries.

</td>
</tr>
<tr>
<td>

Used to improve our products

</td>
<td>

[Yes](/docs/terms)

</td>
<td>

[No](/docs/terms)

</td>
</tr>
</tbody>
</table>

* A customer-submitted request to Gemini may result in one or
more queries to Google Search. You will be charged for each individual search
query performed. See [Counting billed search
queries](/docs/google-search#counting-billed-search-queries).


## Performance {#performance}

The following table compares Gemini Helium with other models across standard benchmarks. Bold values mark the highest score in each row.

<table>
<thead>
<tr>
<th>

Category

</th>
<th>

Benchmark

</th>
<th>

Gemini Helium

</th>
<th>

GPT-6.1 Terra

</th>
<th>

Claude Sonnet 5.5

</th>
</tr>
</thead>
<tbody>
<tr>
<th>

General capabilities

</th>
<th>

AA Index v5.1

</th>
<th>

**55**

</th>
<th>

47

</th>
<th>

52

</th>
</tr>
<tr>
<td>

Agentic coding

</td>
<td>

SWE-sweep (mini-SWE)

</td>
<td>

**9.1%**

</td>
<td>

6.2%

</td>
<td>

6.1%

</td>
</tr>
<tr>
<td></td>
<td>

SWE-sweep (Antigravity CLI)

</td>
<td>

**18.9%**

</td>
<td>

\-

</td>
<td>

\-

</td>
</tr>
<tr>
<td></td>
<td>

Terminal-Bench 4.1 (cheating-adjusted, Antigravity CLI for Gemini)

</td>
<td>

60.0%

</td>
<td>

53.3%

</td>
<td>

**63.9%**

</td>
</tr>
<tr>
<td>

Knowledge work

</td>
<td>

Agents' Last Exam v1.1 (ALE Claw)

</td>
<td>

**74.3%**

</td>
<td>

65.0%

</td>
<td>

68.8%

</td>
</tr>
<tr>
<td></td>
<td>

AutomationBench v1.5 (Pass^5)

</td>
<td>

**52.0%**

</td>
<td>

24.0%

</td>
<td>

35.0%

</td>
</tr>
<tr>
<td>

Multimodal understanding

</td>
<td>

MKA (Climb WSR)

</td>
<td>

**53.8%**

</td>
<td>

43.8%

</td>
<td>

52.0%

</td>
</tr>
<tr>
<td></td>
<td>

Video-MME-v2 (group score)

</td>
<td>

**64.6%**

</td>
<td>

56.7%

</td>
<td>

49.0%

</td>
</tr>
<tr>
<td>

Long context

</td>
<td>

GraphWalks (256k to 1M, BFS F1)

</td>
<td>

**86.8%**

</td>
<td>

76.0%

</td>
<td>

77.9%

</td>
</tr>
<tr>
<td>

Science and reasoning

</td>
<td>

Terminal-Bench-Science 0.1 (native harness)

</td>
<td>

**61.0%**

</td>
<td>

58.3%

</td>
<td>

59.9%

</td>
</tr>
<tr>
<td></td>
<td>

HLE-Diamond

</td>
<td>

**64.7%**

</td>
<td>

47.3%

</td>
<td>

53.3%

</td>
</tr>
</tbody>
</table>

See the [Gemini Helium evaluation methodology](https://deepmind.google/models/evals-methodology/gemini-helium) for details.

