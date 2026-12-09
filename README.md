# Token viewer

A token viewer for chat requests: given a Hugging Face tokenizer and a list of chat messages, it shows the rendered chat and the exact tokens produced by that tokenizer. It has two views on the same model and controller classes: a page in the browser, written in TypeScript, and a terminal view. It downloads tokenizer files only, not the model's neural-network weights.

In class, your group presents what it achieved, in 10 minutes: run it from this README, show what works, follow one click through the processes with breakpoints, and show your AI-use log. Before that, replace every _Yours_ line and every "Starter:" note.

The token viewer uses the tokenizer and Jinja chat template from the selected Hugging Face repository and revision. The task is on the [course task sheet](https://github.com/L3GJ0N/engineering_agentic_ai_systems_hs_aalen/blob/main/exercises/token_viewer/README.md), and its [samples](https://github.com/L3GJ0N/engineering_agentic_ai_systems_hs_aalen/tree/main/exercises/token_viewer/samples) hold the course request's messages. The browser and terminal both use the same controller; all tokenization and capture parsing happen in Python.

Starter: the second exercise turns this repository into a small HumanEval+ comparison, a second page beside the token viewer. [HUMANEVAL.md](HUMANEVAL.md) says what it adds, how to run it and what is yours; the task is in [HUMANEVAL_TASK.md](HUMANEVAL_TASK.md). In a repository made for the second exercise, the token viewer's _Yours_ lines and Starter notes below stay as they are: the comparison gets a README section of its own, as the task sheet's "What your README holds" lists, and the presentation runs from HUMANEVAL.md.

## 1. Run everything

Starter: one member of your group creates the group's own repository from this template, with **Use this template > Create a new repository** on this repository's GitHub page, and adds the others as collaborators. Everyone then clones that repository and works there. [GUIDE.md](GUIDE.md#your-groups-repository) has the steps.

Starter: stuck, or want a guide through this section? [SETUP_PROMPT.md](SETUP_PROMPT.md) holds a prompt for a coding agent that checks your tools and runs these steps with you.

You need four tools:

- **Git** to clone the repository: [git-scm.com](https://git-scm.com/downloads) has it for Windows, macOS and Linux; on macOS, typing `git` in a terminal also offers to install it. Check with `git --version`.
- **uv** for Python: see its [installation guide](https://docs.astral.sh/uv/getting-started/installation/). Check with `uv --version`.
- **Node.js 24 LTS or newer** for the page. On Windows and macOS, use the installer from [nodejs.org](https://nodejs.org/en/download). On Linux, use one of the version managers nodejs.org recommends, for example `nvm install --lts`; the `nodejs` package of a distribution is often too old. Check with `node --version`: v24 or newer.
- **VS Code 1.112 or newer** with the extensions the workspace recommends: Python, Python Debugger and Ruff. **Help > About** shows the version (on macOS, **Code > About Visual Studio Code**); the debug configuration **Full stack: back end + browser** needs 1.112.

In WSL, follow the Linux steps inside WSL: clone into the WSL file system, open the clone in a VS Code WSL window, and never share `.venv` or `node_modules` with Windows.

From a fresh clone, open the repository in VS Code as a workspace, not as a folder: **File > Open Workspace from File**, then choose `token_viewer.code-workspace`. Only then does VS Code use the back end's and the page's own settings and debug configurations, **Full stack: back end + browser**, and the setting that keeps editor AI suggestions off. If you opened the folder with **File > Open Folder**, VS Code offers **Open Workspace** in a notification: choose it. When VS Code asks whether you trust the authors, choose **Yes, I trust the authors**: in Restricted Mode, debugging and tasks are switched off. Open **Terminal > New Terminal**; VS Code asks for a folder, so choose **repository**. Then:

```console
cd backend
uv sync
uv run uvicorn token_viewer.api:app --port 8000
```

The back end now listens on <http://127.0.0.1:8000>; <http://127.0.0.1:8000/docs> lists every route. It does not reload: after you change Python code, stop it with Ctrl+C and start it again ([GUIDE.md](GUIDE.md#debugging) says why). Leave it running and open a second terminal, again in **repository**:

```console
cd frontend
npm ci
npm run dev
```

Open <http://localhost:5173>. Enter the repository and revision, then choose **Load model**. For the course request, use repository `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` and revision `bee7596271d1495f6992ae224aefde4410e816b8`. The first request downloads the tokenizer files from Hugging Face; no model weights are needed. The default course message is “Explain tokenization in one sentence.” Set another chat using the **Messages as JSON** field. Choose a token view, select a token, or load a capture JSON file to inspect its answer, reasoning, and metadata. The browser needs internet access to fetch the tokenizer files.

The terminal view uses the same model and controller:

```console
cd backend
uv run token-viewer
```

By default it loads the course model and revision. Use `uv run token-viewer --help` for options to supply a different repository, revision, messages JSON file, or capture file.

The tests and checks: see [Checks](#checks).

## 2. Process map

While you develop, the page and the back end run in separate processes:

```mermaid
flowchart LR
    B["Browser: TypeScript page"] -->|"HTTP, localhost:5173"| V["Vite dev server"]
    V -->|"/api, 127.0.0.1:8000"| U["uvicorn: API routes"]
    U --> C["RealController"]
    C --> M["RealModel: messages, views, selection"]
    M -->|"load_model command only"| H["Hugging Face: tokenizer files and chat template"]
    T["Terminal process"] --> C2["RealController"]
    C2 --> M2["RealModel: separate process state"]
    M2 -->|"load_model command"| H
```

Vite's proxy passes every request under `/api` on to uvicorn, so the page and the API share one origin and need no CORS. The model fetches public tokenizer files from the selected Hugging Face repository and revision only when `load_model` runs; loading the application or importing its routes stays offline. The terminal runs as a separate Python process and creates its own controller and model. The back end's in-memory messages, selections, and capture disappear when uvicorn restarts; terminal state disappears when that command exits. The full-stack debugger attaches to the back-end Python process and the browser page; use the Python debugger configuration to inspect the separate terminal process.

## 3. Debugging

Stop the back end from section 1 by closing its terminal (**Kill Terminal**) or with Ctrl+C in it, and keep Vite running. Then select **Run and Debug**, choose **Full stack: back end + browser** and click **Start Debugging**.

Set breakpoints in `RealModel.load_model`, `_render_chat`, and `_encode` in `backend/src/token_viewer/model.py`. At `_render_chat`, inspect the message dictionaries, `template_kwargs`, and the rendered chat string. At `_encode`, inspect the full input string, token IDs, vocabulary pieces, and offsets. The browser debugger's Network panel shows the JSON commands and view-model responses; Python's Variables panel shows the in-memory state.

If your code ever reads a key or a Hugging Face token, collapse **Variables** before you share your screen.

## 4. What works

The viewer can:

1. Load a fast Hugging Face tokenizer at a repository and pinned revision, without loading neural-network weights.
2. Render the default chat through the repository's own Jinja chat template, passing `enable_thinking=False` and adding the assistant generation prefix.
3. Switch between the templated chat and plain message text; inspect each token's ID, vocabulary piece, displayed text, start/end offsets, and special-token flag; select tokens in either view.
4. Load a key-free provider capture, show the answer and reasoning as separate re-tokenized views, and display request/response metadata. The capture distinguishes provider-reported prompt-token usage from a local reconstruction.
5. Run the same viewer in the browser and terminal through the shared controller.

To try it, load the course repository and revision in the browser, edit the messages, inspect the chat and text views, select a token, and load a capture file. Run `uv run token-viewer` from `backend` for the terminal view.

## 5. Architecture

| Role | In this repository | May not |
|---|---|---|
| Model | `RealModel` in `model.py`: tokenizer, template, token sequences, capture parsing, and selection state | import a view, a UI library or a web framework such as FastAPI |
| Controller | `RealController` in `real_controller.py`; `wiring.py` chooses it | render anything (HTML, terminal output) |
| View | the page in `frontend/` with its routes in `api.py`; your terminal view | import the tokenizer libraries, contain domain logic |

The Python `ViewModel` is plain data describing the current token view; FastAPI exposes it as JSON and OpenAPI, and the browser renders it. `RealModel` owns the state in each process. The terminal and web API each get their own controller instance. `wiring.py` selects `RealController`, while the route tests explicitly construct `FakeController` so they remain offline. A model here means the domain object in MVC, not a neural-network model.

## 6. Decisions

| Decision | Choice and reason |
|---|---|
| Tokenizer source | Use the course Hugging Face repository at the pinned revision `bee7596271d1495f6992ae224aefde4410e816b8`; pinning makes tokenization reproducible. |
| Libraries | Use Transformers for the fast tokenizer and chat-template application, plus Jinja2 for template rendering. The tokenizer dependency does not load model weights. |
| Template switches | Pass `enable_thinking=False` and `add_generation_prompt=True` when rendering chat, matching the course request and making the assistant prefix visible. |
| Offsets | Count Python string indices (Unicode code points), matching tokenizer offset mappings and slicing the exact view text. |
| Capture metadata | Label provider response fields and usage as reported; label locally reconstructed prompt-token counts as a local estimate, not a provider measurement. |
| MVC | The model owns domain state, the controller adapts commands and builds view-models, and both browser and terminal views consume the same controller contract. The model contains tokenization logic; the neural network is not loaded. |

## 7. AI use

Record prompts and what you learned or decided in [AI_USAGE.md](AI_USAGE.md). Chat and coding agents may help with explanations, reviews, and implementation. Inline editor suggestions remain disabled in the workspace so AI-assisted changes can be prompted and recorded.

_Yours: two or three representative prompts from the log, what you learned from each, and what you decided yourselves._

## 8. HumanEval+ comparison (part 2)

The second exercise adds a HumanEval+ comparison at <http://localhost:5173/humaneval.html>. Its blueprint and terminal walkthrough are in [HUMANEVAL.md](HUMANEVAL.md); the complete requirements are in [HUMANEVAL_TASK.md](HUMANEVAL_TASK.md). Set up `runner/` once with `uv sync`, then run `uv run humaneval status`, `generate`, `import-shared`, `import-sample`, `grade`, `export` or `import` from `backend/`. Use `status` to get the run ID for grading and exporting.

### Results and current status

| Run | Base | Plus |
|---|---:|---:|
| Echo reference | 164/164 | 163/163 |
| Shared GPT-4 archive | 145/164 | 132/163 with a 30-second limit; 127/163 with a fixed 4-second limit |
| Mistral-7B archived sample | 47/164 | 39/163 |

HumanEval/32 is excluded from every local plus denominator. Its pinned plus test expands the result of `candidate(*inp)` into `_poly`; the task's function returns a scalar, so the test raises `TypeError` rather than deciding whether the answer is correct. EvalPlus's published counts include that task: GPT-4 is 145/164 base and 130/164 plus; Mistral-7B is 47/164 and 39/164.

The local GPT-4 grader uses one fixed timeout for every task, unlike EvalPlus's documented default of `max(4 seconds, 4 × ground-truth runtime)` in its [execution guide](https://github.com/evalplus/evalplus/blob/master/docs/execution.md). With a 30-second cap, five answers pass that time out under a fixed 4-second cap: HumanEval/15 (4.871s), /130 (6.490s), /139 (11.552s), /39 (26.966s), and /96 (17.532s). The fixed 4-second rerun therefore scores 127/163; it does not reproduce EvalPlus's per-task timeout policy. EvalPlus publishes GPT-4 at 145/164 base and 130/164 plus. Local plus excludes HumanEval/32, so its denominator is 163. The base counts match exactly; the remaining plus-count difference should not be attributed to timeout policy alone.

The small research question was: **does the stronger plus oracle change which archived model is ahead?** No. GPT-4 leads Mistral-7B on base (145 vs. 47 passes) and on the locally graded plus tasks (132 vs. 39, using the same 30-second cap). These are pass@1 values for one archived answer per task, not estimates of sampling variance.

Two menu items are completed without a live provider key: importing and grading the pinned Mistral-7B sample set, and caching verdicts for unchanged code. Verdict cache hits are reported by `grade`; a changed answer's code hash forces a new verdict. The Mistral sample and GPT-4 archive can be selected as the two sides on the comparison page.

### Implementation decisions

- Each run lives under ignored `backend/runs/`; each answer is an atomic JSON file, so a process can resume task-by-task without rewriting completed answers. A deliberate `--repeat` creates a separate run.
- Generation identity includes the route, model, declared checkpoint details, dataset hash, full prompt-set hash, thinking setting, routing and sampling. Secrets, request timestamps and provider credentials are not stored. Imported archives record only the information they contain.
- Base and extended plus tests are executed separately in the same isolated child, so their two `check()` functions do not overwrite each other. Each verdict records the code hash, oracle-test hash, extractor/runner versions, Python and NumPy versions, and time limit.
- `humaneval-chat-v2` closes fenced blocks even when the closing backticks follow code on the same line and selects the extracted block containing the requested entry point. It never searches reasoning for code.
- The provider client is implemented for the registry's NVIDIA Build route. Thinking is sent off, sampling follows the registry, failed attempts are retained for the next invocation, and HTTP 429 stops the current run while reporting `Retry-After`. Empty and length-limited answers are retained without retrying.
- The hosted route cannot identify the exact checkpoint it serves. The declared Hugging Face repository/revision is provenance, not a provider measurement. The backend never reads provider keys; the CLI reads `NVIDIA_API_KEY` from the ignored local `backend/.env`.
- MVC remains the same: the HumanEval model owns the run store and grading, the read-only store controller builds view-models, the API serves the page, and the CLI handles long-running generation/import/grading/export stages.
- The runner uses one child process per answer and oracle, a timeout, a temporary working directory, and an environment that omits credentials. It is not a security sandbox: model code can still access account files and the network and can consume available memory.

### Not yet complete

There is no local `backend/.env`, so no key was read or requested and no live Nemotron generation was performed. The required 20-task Nemotron run, its grading, and its comparison/export to classmates remain blocked until a group member configures their own key locally. The HTTP path is covered by mocked tests only; it has not been validated against NVIDIA Build.

## Checks

Run each block from the repository folder, each in a terminal of its own:

```console
cd backend
uv run ruff check
uv run ruff format --check
uv run mypy
uv run pytest
```

```console
cd frontend
npm run build
npm run types:check
```

Starter: the route tests send requests to the app inside the test process, against the fake controller, and `test_controller.py` checks the controller interface itself; none of them needs a server or the network.

`npm run build` type-checks the page with `tsc` and then builds it. `npm run types` and `npm run types:check` read the description of the running back end, so they need a back end started after your last change to the Python code: restart it first. `npm run types:check` fails when `src/schema.d.ts` no longer matches the view-models.

## Versions

The back end needs Python 3.11 or newer; uv installs Python 3.13, which `backend/.python-version` names, if it is missing. `backend/uv.lock` pins FastAPI 0.159, uvicorn 0.54, Pydantic 2.14, Transformers 5.26 and Jinja2 3.1. `frontend/package-lock.json` pins Vite 8.3 and TypeScript 5.9. Keep TypeScript at 5.9: [GUIDE.md](GUIDE.md#versions) says why.

## Troubleshooting

| What you see | Check |
|---|---|
| **Run and Debug** offers no configurations, or no **Full stack: back end + browser** | VS Code opened a folder, not the workspace. Use **File > Open Workspace from File** and choose `token_viewer.code-workspace`: the full-stack configuration exists only there. |
| Starting **Full stack: back end + browser** reports "Configured debug type 'editor-browser' is not supported" | VS Code is older than 1.112. Update it with **Help > Check for Updates** (on macOS, **Code > Check for Updates**). Until then, start **Back end: uvicorn**, then **Front end: browser (Edge)** or **(Chrome)**. |
| **Run and Debug** and the task **uv: sync** do nothing, and the status bar says **Restricted Mode** | You chose not to trust the folder. Click **Restricted Mode** and choose **Trust**: it is your group's code. |
| The page says "Waiting for the back end…" | Expected while the back end works on a command or waits at a breakpoint. At a breakpoint, click **Continue** in the debug toolbar. |
| The page says "Waiting for the back end to start (HTTP 502)…" or "The back end does not answer (HTTP 502).", or a command fails with HTTP 502 | The back end is not running; Vite's terminal shows "http proxy error". Start it (section 1) or the debugger (section 3). On the first load, the page keeps asking for 20 seconds; after that, click **Retry**. After a failed command, send it again. |
| The page says "No answer from the page's server. Is npm run dev still running?", or <http://localhost:5173> does not load | Vite is not running, and no debug configuration starts it. Start it in a terminal in `frontend` with `npm run dev`. |
| <http://127.0.0.1:8000> answers `{"detail":"Not Found"}`, or <http://127.0.0.1:8000/docs> stays blank | Expected: no route serves `/`. The page at `/docs` loads its scripts from cdn.jsdelivr.net, so it needs the internet. |
| A command fails with HTTP 500 | Python raised an exception: a bug. uvicorn prints the traceback in its terminal; under the debugger, that is the terminal **Python Debug Console**. |
| Python breakpoints never stop, but the page works | Another back end still holds port 8000, so the debugger's uvicorn stopped at once; its terminal shows "error while attempting to bind on address". Click **Stop**, stop the other back end with Ctrl+C in its terminal or by closing that terminal (**Kill Terminal**), and start debugging again. |
| uvicorn stops with "error while attempting to bind on address ('127.0.0.1', 8000)" | Another back end already runs on port 8000, in a terminal or under the debugger. Stop it with Ctrl+C in its terminal, by closing that terminal (**Kill Terminal**), or with **Stop** in the debug toolbar. On Windows the message goes on with "[winerror 10048]" and a text in the language of Windows. |
| `npm run dev` stops because port 5173 is in use | Another Vite server is still running. Stop it with Ctrl+C in its terminal, or close that terminal (**Kill Terminal**). |
| `npm run types` or `npm run types:check` stops with "ResolveError: fetch failed" and "ECONNREFUSED 127.0.0.1:8000" | The back end is not running. Start it, then run the command again. |
| On Windows, PowerShell refuses to run `npm` with a message that points to `about_Execution_Policies` (in English: "running scripts is disabled on this system") | Type `npm.cmd` instead of `npm`, or allow local scripts for your Windows account with `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`; this setting stays until you change it. |
| On Windows, `npm ci` fails with EPERM, or `uv sync` fails with "os error 32" | Vite or the back end still runs and holds a file. Stop it with Ctrl+C, by closing its terminal (**Kill Terminal**) or with the debug toolbar's **Stop**, then run the command again. |
| On Windows, `uv run mypy` stops with "DLL load failed while importing mypy", followed by a text in the language of Windows (in English: "The filename or extension is too long"), `uv run ruff check` with "os error 3", or Git with "Filename too long" | The clone lies too deep for the Windows path limit. Clone it into a short folder, such as `C:\Users\<name>\repos\token-viewer`, outside OneDrive. |
| A terminal does not know `uv` or `npm`, or the task **uv: sync** cannot find uv | Restart VS Code after installing uv or Node.js, so that its terminals and tasks get the new PATH. Then check with `uv --version` and `node --version`. |
| **Front end: browser (Edge)** or **(Chrome)** reports "Unable to attach to browser" or "Could not find any debuggable target", or the browser is not installed | Use the integrated browser, as **Full stack: back end + browser** does. On some Windows setups Edge restarts itself in a new process when VS Code starts it, and the debugger loses it. |
