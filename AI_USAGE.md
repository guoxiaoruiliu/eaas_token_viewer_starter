# AI use log

Record each prompt to a coding agent or chatbot about this project, along with what you learned or chose as a result. AI assistance may include explanations, suggestions, reviews, or code changes.

- Log each prompt when you send it, as one row: the date, the tool or model, the prompt as written, and what you took from the answer.
- A short prompt goes into the table as written. For a long prompt, or one with a line break or a `|`, write "see P1" (P2, P3, ...) in the prompt column and paste the prompt word for word under [Long prompts](#long-prompts).
- Never paste keys, access tokens (such as a Hugging Face token), passwords or personal data. Replace them with `<removed>`.
- The earlier conversation is available only as summarized history, without per-turn dates or model labels; those rows say so rather than guessing.

| Date | Tool or model | Prompt, as written | What we took from the answer |
|---|---|---|---|
| Not recorded | Copilot SDK in VS Code | "check  project token_viewer, tell me the big picture  how to do it|
| Explain the project as a complete system and outline its implementation stages. |
| Not recorded | Copilot SDK in VS Code | "check my tokenizer previous homework | 
| Reuse the earlier tokenizer work where it fits instead of duplicating Part 1. |
| Not recorded | Copilot SDK in VS Code | "yes help me reuse it here, and of course make it complete" | Integrate the prior tokenizer project and finish the required functionality. |
| Not recorded | Copilot SDK in VS Code | "this project’s instructions say coding agents may provide **hints and review, not the solution**.  
| Not recorded | Copilot SDK in VS Code | "teach me to do this project step by step" | The user initially wanted an instructional walkthrough. |
| Not recorded | Copilot SDK in VS Code | "all checked" | Continue after the user confirmed the previous checks. |
| Not recorded | Copilot SDK in VS Code | see P1 | Clarify the difference between a tokenizer and a transformer/model, then proceed with the installed dependency context. |
| Not recorded | Copilot SDK in VS Code | 
| Prioritize implementation and focused verification over a tutorial-only plan. |
| Not recorded | Copilot SDK in VS Code |  The user authorized implementation; keep the completed tokenizer exercise intact while finishing Part 2. |
| Not recorded | Copilot SDK in VS Code | Explain the purpose of implementation choices in the project notes and handoff. |
| Not recorded | Copilot SDK in VS Code | already downloaded them in the required folders , check |
| Verify pinned local archives before redownloading or changing data. |
| Not recorded | Copilot SDK in VS Code Report completed work and remaining blockers clearly. |
| Not recorded | Copilot SDK in VS Code |  Focus remaining on the HumanEval+ exercise. |
| Not recorded | Copilot SDK in VS Code | "tell me the structure and big picture of part, the blueprint provided  Use the assignment blueprint to identify deliverables and their dependencies. |
| Not recorded | Copilot SDK in VS Code | "continue the rest" | Finish provider-independent deliverables, test them, and state that a real model run needs the user's local key. |

## Long prompts

Each prompt sits between two lines of four backticks, so code blocks inside the prompt stay intact.

### P1

````text
D:\Germany\Engineering Agentic AI Systems\3 eaas_token_viewer_starter\backend> uv add transformers
Resolved 50 packages in 3.12s
      Built token-viewer @ file:///D:/Germany/Engineering%20Agentic%20AI%20Systems/3%20eaas_token_viewer_starter/backendPrepared 8 packages in 17.97s
Uninstalled 1 package in 15ms
░░░░░░░░░░░░░░░░░░░░ [0/19] Installing wheels... warning: Failed to hardlink files; falling back to full copy. This may lead to degraded performance.
         If the cache and target directories are on different filesystems, hardlinking may not be supported.
         If this is intentional, set `export UV_LINK_MODE=copy` or use `--link-mode=copy` to suppress this warning.
Installed 19 packages in 8.70s
 + filelock==4.3.3
 + fsspec==2026.9.0
 + hf-xet==1.8.0
 + huggingface-hub==2.6.0
 + kernels==0.19.1
 + markdown-it-py==4.3.0
 + mdurl==4.3.0
 + numpy==2.5.5
 + pyyaml==6.0.4
 + regex==2026.12.6
 + rich==15.0.0
 + safetensors==0.8.0
 + shellingham==1.5.4
 ~ token-viewer==0.1.0 (from file:///D:/Germany/Engineering%20Agentic%20AI%20Systems/3%20eaas_token_viewer_starter/backend)
 + tokenizers==0.23.3
 + tomlkit==0.15.3
 + tqdm==4.70.1
 + transformers==5.26.0
 + typer==0.29.3
````
