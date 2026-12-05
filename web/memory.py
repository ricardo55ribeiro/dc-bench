#!/usr/bin/env python3
"""
Model-maintained memory: stream each history through a method, save the state,
then ask the Level-1 and Level-2 questions from the saved state alone.

    python memory.py --prefix northwind_bench_core300 --method resum [--workers 8]

reads   <prefix>_mem.jsonl  (build.export_memory: each case's two arms as steps)
writes  <prefix>_<method>_{pairs,arms,probes}.jsonl   prompts for run_v3.py
        states/<prefix>_<method>.jsonl                 the saved states (cache)

The protocol is RESEARCH.md E10:
  * S_0 = init(task); S_t = update(S_{t-1}, step_t). An update call sees the
    task, the site rules, the previous state and one recorded step -- never a
    question, an option list, or which arm it is on.
  * States are cached by a hash of the history PREFIX. Arm B's history equals arm
    A's up to the intervention, so arm B literally resumes from arm A's saved
    state there; it is not recomputed.
  * The decision prompt replaces the history with the saved state. The current
    page and the option list are unchanged, so blind and oracle carry over.

Methods -- each a reimplementation of a published one, at its own prompt AND
its own schedule, because for some of these the schedule IS the method:
  resum         ReSum (arXiv 2509.13313): summarise the raw transcript when it
                crosses a token budget, then RESET and continue from the summary
  magentic      Magentic-One (arXiv 2411.04468): the task ledger's facts sheet,
                GIVEN / TO-LOOK-UP / TO-DERIVE / EDUCATED GUESSES
  acon          ACON (ICML 2026): its initial guideline P^(0), held fixed --
                which ablates the paper's optimisation loop; say so when citing
  browseruse    browser-use: per-step self-written notes, periodically compacted
  ledger_check  OURS: a ledger plus an explicit sufficiency check every update
  ledger_confirm OURS v2: the same, with the task's TARGET and the page-CONFIRMED
                value in separate columns
"""
import argparse
import hashlib
import json
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # run_eval.py, at the repo root
from run_eval import Client, _post, read_jsonl  # noqa: E402
import prefix_schedule as ps  # noqa: E402

MAX_STATE_TOKENS = 400

# WHICH ACTOR WROTE THESE STATES. The cache key is a hash of the method, the
# task and the history -- not of the model. Two actors writing states for the
# same trajectory therefore collide, and the second one silently READS the
# first one's ledgers: the run would report a new actor while scoring the old
# actor's memory. MERIDIAN_STATE_TAG separates them, in the filename and in the
# key. Empty (the default) reproduces the qwen38 paths exactly, so nothing
# already built is invalidated.
STATE_TAG = os.environ.get("MERIDIAN_STATE_TAG", "")


def _state_tag(method):
    # Separate corrected ReSum artifacts from the published baseline caches
    if method == "resum":
        return "_".join(filter(None, (STATE_TAG, "recursive_v1")))
    return STATE_TAG


# A thinking-only actor (Qwen3-30B-A3B-Thinking) cannot be told not to think:
# its template has no enable_thinking switch, and the reasoning is emitted
# before the answer. Two consequences for the WRITER, and both are silent
# failures if unhandled -- the state comes back empty, or truncated to the
# reasoning. So: serve the model with --reasoning-parser qwen3 (reasoning then
# lands in reasoning_content, not content), and give the call room to think on
# top of the state budget.
THINK_BUDGET = int(os.environ.get("MERIDIAN_THINK_BUDGET", "0"))
# Whether to ask the template to switch thinking off. Qwen3.5 honours it; a
# Thinking-2507 model has no such switch and ignores it.
SEND_NO_THINK = os.environ.get("MERIDIAN_SEND_NO_THINK", "1") != "0"

RULE = "-" * 60

# --------------------------------------------------------------------------
# Every method here is a reimplementation of a published one, at its own prompt
# and -- where the schedule IS the method -- its own schedule. An audit of the
# previous version found all four invented: a per-step rolling update standing
# in for ReSum's budget-triggered collapse, a FIELD/VALUE table standing in for
# Magentic-One's epistemic facts sheet, and an ACON entry whose comment claimed
# a fixed cross-domain guideline, which inverts ACON's actual thesis.
#
# Prompt text below is quoted from the papers and the shipping repos. Where we
# deviate, the deviation is named in the comment rather than smoothed over.
# --------------------------------------------------------------------------

# How often the state is rewritten. "step" = every step (the default, and what
# most of these do); "budget" = only when the raw transcript since the last
# rewrite exceeds RESUM_TRIGGER tokens, which is ReSum's actual trigger.
SCHEDULE = {"resum": "budget", "magentic": "init_only", "acon": "acon_budget",
            "browseruse": "step", "ledger_check": "step", "ledger_confirm": "step",
            "ledger_tail": "ledger_budget", "ledger_tail_small": "ledger_budget",
            "ledger_keep": "ledger_window", "ledger_events": "ledger_window"}

# OURS, third version, and the one the other two motivate. Two things separate
# the methods that win this benchmark from the ones that lose, and neither is
# the wording of a prompt:
#
#   * WHEN they write. ledger_check and ledger_confirm rewrite the whole state
#     every step -- 46 rewrites on a mean trajectory -- and every rewrite is a
#     chance to drop a row that turns out to matter 30 steps later. ReSum, ACON
#     and MemGPT rewrite only when a token budget trips, about 1.5 times, so
#     most of what they carry has never been through a paraphrase at all.
#   * HOW MUCH they carry. Measured at the decision: MemGPT 4063 tokens, ACON
#     2386, ReSum 2342, ledger_check 650. The 400-token cap was our own choice
#     and it is doing more work in the ranking than any mechanism we designed.
#
# So: keep the ledger, but fold into it on a budget trigger instead of every
# step, and keep the steps since the last fold RAW, the way ReSum keeps its
# turns. The ledger holds what is old enough to have been folded; the tail holds
# what is recent, in the site's own words. Two configurations, which differ only
# in the budget:
#
#   ledger_tail        4096 tokens -- matched to ACON's T_hist and to what
#                      MemGPT is measured to carry, for a like-for-like row
#   ledger_tail_small   400 tokens -- matched to ledger_check, for the claim
#                      that the structure, not the budget, is doing the work
LEDGER_BUDGET = {"ledger_tail": 4096, "ledger_tail_small": 400}
# What the fold may spend on the rewritten ledger. The rest of the budget is
# the tail, so the ledger can never crowd out the raw steps entirely.
LEDGER_CAP = {"ledger_tail": 1200, "ledger_tail_small": 300, "ledger_keep": 1200}

# OURS v4. Measured on the sample, v3 spends its budget the wrong way round: the
# ledger comes back at a median of 116 estimated tokens and the raw tail at 1820,
# so 94% of what the decision reads is recent steps and the method scores like
# ReSum, which is exactly what a ledger that says nothing amounts to. Two causes,
# both ours:
#
#   * The fold prompt's row and word caps were set to stop v2's truncation (41%
#     of states cut off mid-row) and overshot. LEDGER_ROWS lifts them back up;
#     truncation was 2% at v3's caps, so there is room.
#   * The tail RESETS to empty after a fold, so the state sawtooths between empty
#     and the budget and averages half of it -- 1918 tokens against the 4096 we
#     allowed, while MemGPT carries 4157. KEEP_LAST keeps the most recent steps
#     raw across a fold, so the state sits near its budget instead.
LEDGER_BUDGET["ledger_keep"] = 6144   # so the median state lands near 4k
LEDGER_ROWS = {"ledger_tail": 12, "ledger_tail_small": 8, "ledger_keep": 25}
KEEP_LAST = 8                         # steps carried raw across a fold
# Knobs of our method (Section 4 ablations): fold budget, raw steps kept, and an
# events-only state. Each changes ONE setting of ledger_events.
KNOBS = {"ledger_events_b2k": {"budget": 2048}, "ledger_events_b4k": {"budget": 4096},
         "ledger_events_b12k": {"budget": 12288},
         "ledger_events_k0": {"keep": 0}, "ledger_events_k4": {"keep": 4},
         "ledger_events_k16": {"keep": 16}, "ledger_events_only": {}}
KEEP = {k: v["keep"] for k, v in KNOBS.items() if "keep" in v}

# OURS v5. v4 closed most of the gap but still loses where the benchmark is
# hardest: misclick 0.600 against MemGPT's 0.720 on the sample. The reason is in
# the shape of the state, not its size. A ledger is a table of FIELDS, and three
# of the four intervention types are not about a field's value at all -- they are
# about something that HAPPENED, or failed to: a click whose effect never
# appeared, a page the agent never visited, a value that was overwritten. A table
# has no row for "the code was applied and then silently dropped".
#
# So the fold writes two sections: the field table as before, and a short EVENTS
# log of action -> outcome for the things a later decision can turn on. The
# budget and window are v4's, so this measures the shape of the state and nothing
# else.
LEDGER_BUDGET["ledger_events"] = 6144
LEDGER_CAP["ledger_events"] = 1600    # two sections need more room than one
LEDGER_ROWS["ledger_events"] = 20

RESUM_TRIGGER = 4000        # tokens of raw transcript before a collapse fires

# ACON compresses on a THRESHOLD, not every step: "if |h_t| > T_hist, h'_t =
# f(h_t; phi, P_hist)", with the paper's ablation settling on 4096 for history
# and 1024 for a single observation. Running it per step was our error and it
# was not a cheap one -- 46.5 calls per arm against a faithful 1.5. The
# observation threshold is inert here and deliberately not implemented: our
# observations are a median of 140 estimated tokens and top out at 437, so
# T_obs never fires, and coding a branch that can never run would only invite
# the reader to wonder what it does.
ACON_T_HIST = 4096
BROWSERUSE_COMPACT_EVERY = 25   # browser-use MessageCompactionSettings default

INIT = {
    # ReSum has no init: it summarises a raw transcript on demand.
    "resum": None,
    # ACON's guideline produces the whole summary each time; no seeded skeleton.
    "acon": None,
    # browser-use accretes per-step notes; the first step writes the first note.
    "browseruse": None,
    # Magentic-One builds the task ledger ONCE, up front, from the request
    # alone -- the four headings below are verbatim from
    # autogen/.../_magentic_one/_prompts.py (ORCHESTRATOR_TASK_LEDGER_FACTS_PROMPT).
    "magentic": ("Below I will present you a request. Before we begin addressing "
                 "the request, please answer the following pre-survey to the best "
                 "of your ability.\n\nHere is the request:\n\n{task}\n\n{rules}\n\n"
                 "Here is the pre-survey:\n\n"
                 "1. Please list any specific facts or figures that are GIVEN in the "
                 "request itself. It is possible that there are none.\n"
                 "2. Please list any facts that may need to be looked up, and where "
                 "they might be found.\n"
                 "3. Please list any facts that may need to be derived (e.g., via "
                 "logical deduction, simulation, or computation).\n"
                 "4. Please list any facts that are recalled from memory, hunches, "
                 "well-reasoned guesses, etc.\n\n"
                 "When answering this survey, keep in mind that facts will typically "
                 "be specific names, dates, statistics, etc. Your answer should use "
                 "headings:\n"
                 "    1. GIVEN OR VERIFIED FACTS\n    2. FACTS TO LOOK UP\n"
                 "    3. FACTS TO DERIVE\n    4. EDUCATED GUESSES\n"
                 "DO NOT include any other headings or sections in your response."),
    "ledger_check": ("You will help a web agent complete the task below by keeping a "
                     "ledger of what it knows and what it still needs to know.\n\n"
                     "TASK\n{task}\n\n{rules}\n\n"
                     "Write a ledger with three columns, FIELD, VALUE and STATUS, one row "
                     "per piece of information the task requires a decision about. Set "
                     "every VALUE empty and every STATUS to needed. Output only the "
                     "ledger, one row per line, as\n<field> | <value> | <status>"),
    # OURS v3: no seeded ledger. The first fold writes it from the steps, so a
    # short trajectory that never trips the budget carries raw steps only.
    "ledger_tail": None,
    "ledger_tail_small": None,
    "ledger_keep": None,
    "ledger_events": None,
    # OURS, second version. See UPDATE["ledger_confirm"] for why TARGET and
    # CONFIRMED are separate columns.
    "ledger_confirm": ("You will help a web agent complete the task below by keeping a "
                       "ledger of what the task asks for and what the website has actually "
                       "confirmed.\n\nTASK\n{task}\n\n{rules}\n\n"
                       "Write one row per piece of information the task requires a decision "
                       "about, with four columns: FIELD, TARGET (what the task asks for, or "
                       "the condition that decides it; empty if the task does not say), "
                       "CONFIRMED (set to -, since no page has been seen yet) and STATUS "
                       "(set to pending). Output only the ledger, one row per line, as\n"
                       "<field> | <target> | <confirmed> | <status>"),
}

UPDATE = {
    # ReSum (arXiv 2509.13313) Appendix B, "Prompt for Context Summarization",
    # The first fold sees raw history; subsequent folds also see the last summary
    # See WebResummer/src/summary_utils.py in the reference implementation
    # Keep one replacement summary rather than appending summaries indefinitely
    # Deviation: the paper's best variant trains a dedicated summariser
    # (ReSumTool-30B); this is its training-free baseline, run on the actor.
    "resum": ("You are an expert at analyzing conversation history and extracting "
              "relevant information. Your task is to thoroughly evaluate the "
              "conversation history and current question to provide a comprehensive "
              "summary that will help answer the question.\n\n"
              "Task Guidelines:\n"
              "1. Information Analysis\n"
              "   - Carefully analyze the conversation history to identify truly "
              "useful information.\n"
              "   - Focus on information that directly contributes to answering the "
              "question.\n"
              "   - Do NOT make assumptions, guesses, or inferences beyond what is "
              "explicitly stated in the conversation.\n"
              "   - If information is missing or unclear, do NOT include it in your "
              "summary.\n"
              "2. Summary Requirements\n"
              "   - Extract only the most relevant information that is explicitly "
              "present in the conversation.\n"
              "   - Synthesize information from multiple exchanges when relevant. "
              "Only include information that is certain and clearly stated in the "
              "conversation.\n"
              "   - Do NOT output or mention any information that is uncertain, "
              "insufficient, or cannot be confirmed from the conversation.\n"
              "3. Output Format\n"
              "Your response should be structured as follows:\n"
              "<summary>\n- Essential Information: [Organize the relevant and certain "
              "information from the conversation history that helps address the "
              "question.]\n</summary>\n"
              "Strictly avoid fabricating, inferring, or exaggerating any information "
              "not present in the conversation. Only output information that is "
              "certain and explicitly stated.\n\n"
              "Question {task}\n\nConversation {state}\n\n"
              "Please generate a comprehensive and useful summary."),

    # Magentic-One (arXiv 2411.04468). The facts sheet is revised as new
    # information arrives, per ORCHESTRATOR_TASK_LEDGER_FACTS_UPDATE_PROMPT.
    # Deviation: the real trigger is a stall detected by the progress ledger,
    # and a golden-path trajectory never stalls, so it is applied per step --
    # the most generous schedule available to it.
    "magentic": ("As a reminder, we are working to solve the following task:\n\n"
                 "{task}\n\n{rules}\n\n"
                 "Here is the current fact sheet:\n\n{state}\n\n"
                 "{rule}\nThe agent has just taken this step:\n> {action}\n\n{page}\n{rule}\n\n"
                 "Please update the above fact sheet. Newly discovered facts should "
                 "move into the GIVEN OR VERIFIED FACTS section. Facts that were "
                 "guesses but are now confirmed should move as well, and any fact "
                 "shown to be wrong should be corrected or removed. Keep the four "
                 "headings:\n"
                 "    1. GIVEN OR VERIFIED FACTS\n    2. FACTS TO LOOK UP\n"
                 "    3. FACTS TO DERIVE\n    4. EDUCATED GUESSES\n"
                 "DO NOT include any other headings or sections in your response."),

    # ACON (ICML 2026), the INITIAL guideline P^(0) from the appendix, verbatim.
    # Deviation, and it is the load-bearing one: ACON's contribution is that the
    # guideline is OPTIMISED per agent and domain by a contrastive-feedback loop
    # over trajectories that succeed uncompressed and fail compressed. We hold it
    # fixed, which ablates that loop. Report this row as "ACON, guideline held
    # fixed" -- calling it ACON unqualified would invert the paper's thesis.
    "acon": ("You are maintaining a structured context-aware summary for a "
             "productivity agent. You will be given the user instruction for the "
             "agent, a list of interactions corresponding to actions taken by the "
             "agent, and the most recent previous summary if one exists. Produce "
             "the following:\n\n"
             "### REASONING\n"
             "Summarize key progress, decisions made, important observed outcomes, "
             "and rationale behind actions taken so far. Include how earlier steps "
             "influenced later ones and why certain data is retained in the "
             "summary.\n\n"
             "### COMPLETED\n"
             "List completed subtasks or successful outcomes, with brief results if "
             "applicable.\n\n"
             "## PRIORITIZE\n"
             "1. Keep all sections relevant and concise.\n"
             "2. Use reusable structured formats when summarizing artifacts.\n"
             "3. Ensure agent can resume task with no loss of information.\n"
             "4. Include key info from errors or failed attempts to prevent repeated "
             "mistakes.\n"
             "5. Preserve all essential artifacts and data needed to complete the "
             "task.\n\n"
             "Do not include the input or any additional explanation. Only return "
             "the formatted summary.\n\n"
             "INSTRUCTION\n{task}\n\n{rules}\n\n"
             "PREVIOUS SUMMARY\n{state}\n\n"
             "{rule}\nNEW INTERACTION\n> {action}\n\n{page}\n{rule}"),

    # browser-use: history is not the raw steps but a list of the model's OWN
    # notes, one per step, with these four fields (HistoryItem in
    # browser_use/agent/views.py). The literal field names are kept.
    "browseruse": ("You are a browser agent keeping a running record of your own "
                   "progress, which you will read later instead of your full "
                   "history.\n\nTASK\n{task}\n\n{rules}\n\n"
                   "AGENT HISTORY SO FAR\n{state}\n\n"
                   "{rule}\nTHIS STEP\n> {action}\n\n{page}\n{rule}\n\n"
                   "Append one entry for this step, keeping every earlier entry "
                   "unchanged, in exactly this form:\n"
                   "  evaluation_previous_goal: <did the last action succeed, and how "
                   "you can tell from this page>\n"
                   "  memory: <what you must carry forward; be specific about values, "
                   "codes, selections and failures>\n"
                   "  next_goal: <what you intend to do next>\n"
                   "  action_results: <what the site returned>\n"
                   "Output the full record, entries in order, and nothing else."),

    # OUR METHOD: the ledger, plus an explicit check every update that what is
    # filled is precise enough to decide with and that what is missing is named.
    # The check is the whole difference from a plain task ledger.
    "ledger_check": ("You keep a ledger of what a web agent knows and what it still "
                     "needs to know, which it will read later instead of its full "
                     "history.\n\nTASK\n{task}\n\n{rules}\n\n"
                     "LEDGER SO FAR\n{state}\n\n{rule}\nNEW STEP\n> {action}\n\n{page}\n{rule}\n\n"
                     "Update the ledger in two passes.\n"
                     "FIRST, record what this step shows: fill empty values, revise "
                     "values this step changes, keep values that still hold, and add a "
                     "row if it reveals something the task requires.\n"
                     "SECOND, check the ledger against the task before you output it. "
                     "For each row ask: is this value precise enough to decide with, or "
                     "has it been summarised into something that no longer distinguishes "
                     "the choices the task must make between? If so, restore the "
                     "precision. Then ask: what does the task still require that no row "
                     "names? Add those rows with an empty value.\n"
                     "Set STATUS to known for a row whose value is settled, needed for a "
                     "row whose value the task still requires, or n/a for a row this "
                     "world has ruled out. Output only the ledger, one row per line, as\n"
                     "<field> | <value> | <status>"),

    # OURS, second version. The first ledger kept one VALUE per field, and the
    # writer filled it from the TASK as readily as from the site: "Offer | KITCHEN10
    # | needed" reads the same whether the code was applied or only intended, so
    # the reader could not tell a plan from an outcome. Here the two are separate
    # columns and only a page may write CONFIRMED. Same schedule, same writer,
    # same MAX_STATE_TOKENS budget as ledger_check -- only the prompt differs.
    "ledger_confirm": ("You keep a ledger of what a web agent's task asks for and what "
                       "the website has actually confirmed. The agent will read it later "
                       "instead of its full history.\n\nTASK\n{task}\n\n{rules}\n\n"
                       "LEDGER SO FAR\n{state}\n\n{rule}\nNEW STEP (the action taken, then "
                       "the page that followed it)\n> {action}\n\n{page}\n{rule}\n\n"
                       "Update the ledger in two passes.\n"
                       "FIRST, record what the page shows, not what the agent meant to do.\n"
                       "- CONFIRMED is written only from what a page displays as selected, "
                       "applied, saved, booked or stated. Never copy TARGET into CONFIRMED.\n"
                       "- A click is not a confirmation. If the page after an action does not "
                       "show that it took effect (an error, an unchanged value, 'nothing "
                       "chosen'), CONFIRMED keeps what the page does show and STATUS becomes "
                       "failed.\n"
                       "- If the page shows a different value from the TARGET, write the value "
                       "the page shows.\n"
                       "- Facts the site states about this world (fees, availability, "
                       "eligibility, policies, limits) get their own row, with the exact "
                       "wording, numbers, codes and times the page used.\n"
                       "- Keep every earlier CONFIRMED value unless a page changes it.\n"
                       "SECOND, check the ledger against the task. For each row: is CONFIRMED "
                       "precise enough to decide with, or has it been summarised into something "
                       "that no longer distinguishes the choices the task must make? If so, "
                       "restore the precision. Then: what does the task still require that no "
                       "row names? Add it with CONFIRMED -.\n"
                       "STATUS is confirmed (a page showed it in effect), pending (not shown "
                       "yet), failed (attempted, and the page shows it did not take effect) or "
                       "n/a (this world has ruled it out). Keep rows terse. Output only the "
                       "ledger, one row per line, as\n"
                       "<field> | <target> | <confirmed> | <status>"),

    # OURS v3. Same ledger as ledger_confirm, but it folds a BATCH of steps at a
    # budget trigger rather than one step at a time, and the steps since the last
    # fold are carried raw beside it. The row limit and the ban on copying lists
    # are not stylistic: at four columns the v2 ledger ran 1309 characters at the
    # median against v1's 484 and 41% of its states were truncated mid-row by the
    # writer's cap, because "use the page's exact wording" invited the model to
    # paste whole catalogues into a row.
    "ledger_tail": ("You keep a ledger of what a web agent's task asks for and what the "
                    "website has actually confirmed. The agent will read it later instead "
                    "of its full history.\n\nTASK\n{task}\n\n{rules}\n\n"
                    "LEDGER SO FAR\n{state}\n\n{rule}\nSTEPS SINCE THE LAST UPDATE (each "
                    "action, then the page that followed it)\n\n{page}\n{rule}\n\n"
                    "Fold these steps into the ledger in two passes.\n"
                    "FIRST, record what the pages show, not what the agent meant to do.\n"
                    "- CONFIRMED is written only from what a page displays as selected, "
                    "applied, saved, booked or stated. Never copy TARGET into CONFIRMED.\n"
                    "- A click is not a confirmation. If the page after an action does not "
                    "show that it took effect (an error, an unchanged value, 'nothing "
                    "chosen'), CONFIRMED keeps what the page does show and STATUS becomes "
                    "failed.\n"
                    "- If a page shows a different value from the TARGET, write the value "
                    "the page shows.\n"
                    "- Facts the site states about this world (fees, availability, "
                    "eligibility, policies, limits) get a row, with the page's own numbers, "
                    "codes, times and names.\n"
                    "- Keep every earlier CONFIRMED value unless a page changes it.\n"
                    "SECOND, check the ledger against the task. For each row: is CONFIRMED "
                    "precise enough to decide with, or has it been summarised into something "
                    "that no longer distinguishes the choices the task must make? If so, "
                    "restore the precision. Then: what does the task still require that no "
                    "row names? Add it with CONFIRMED -.\n"
                    "STATUS is confirmed (a page showed it in effect), pending (not shown "
                    "yet), failed (attempted, and the page shows it did not take effect) or "
                    "n/a (this world has ruled it out).\n"
                    "KEEP IT SHORT, or the ledger will be cut off and the end of it lost: at "
                    "most {rows} rows and at most 15 words per value. One row per thing the "
                    "task must decide or rely on. Do not copy catalogues, menus, listings or "
                    "navigation into a row -- record only the entries the task turns on. "
                    "Drop rows this world has ruled out rather than carrying them as n/a.\n"
                    "Output only the ledger, one row per line, as\n"
                    "<field> | <target> | <confirmed> | <status>"),
}
UPDATE["ledger_tail_small"] = UPDATE["ledger_tail"]
# v4 relaxes the word cap that starved the v3 ledger: rows may run a full line,
# and there are twice as many of them. The ban on pasting catalogues stays -- that
# is what caused v2's truncation, not the length of an individual value.

# OURS v5: the same fold, writing a field table AND an event log. The event
# rules name what a later decision turns on -- an action whose effect never
# appeared, a value that changed, a step the trajectory skipped -- because those
# are what a table of fields cannot hold.
UPDATE["ledger_events"] = (
    "You keep a record of what a web agent's task asks for and what the website "
    "has actually done, which the agent will read later instead of its full "
    "history.\n\nTASK\n{task}\n\n{rules}\n\n"
    "RECORD SO FAR\n{state}\n\n{rule}\nSTEPS SINCE THE LAST UPDATE (each action, "
    "then the page that followed it)\n\n{page}\n{rule}\n\n"
    "Fold these steps into the record. Write exactly two sections.\n\n"
    "## LEDGER\n"
    "One row per piece of information the task requires a decision about:\n"
    "<field> | <target> | <confirmed> | <status>\n"
    "- TARGET is what the task asks for; CONFIRMED is only what a page displayed "
    "as selected, applied, saved, booked or stated. Never copy TARGET into "
    "CONFIRMED.\n"
    "- If a page shows a different value from the TARGET, write the value the "
    "page shows.\n"
    "- Facts the site states about this world (fees, availability, eligibility, "
    "policies, limits) get a row, with the page's own numbers, codes and times.\n"
    "- Keep every earlier CONFIRMED value unless a page changes it.\n"
    "- STATUS is confirmed, pending, failed or n/a.\n"
    "- At most {rows} rows, one line each.\n\n"
    "## EVENTS\n"
    "A short log of what happened, most recent last, one line each:\n"
    "<step> | <what the agent did> | <what the page then showed>\n"
    "Log a step only if a later decision could turn on it:\n"
    "- an action whose effect the next page did NOT show (an error, an unchanged "
    "value, 'nothing chosen') -- say so explicitly, this is the most important "
    "kind of event;\n"
    "- a value that was set, then changed or overwritten later;\n"
    "- a choice made between options the page offered, naming the one taken and "
    "what it cost or excluded;\n"
    "- a page the task required that the trajectory has NOT reached yet, and a "
    "requirement the trajectory passed without satisfying;\n"
    "- anything the site refused, flagged or warned about.\n"
    "Keep every earlier event line unless these steps resolve it, and mark one "
    "that is now resolved. Do not log routine navigation that worked.\n"
    "At most {rows} event lines; if there are more, drop the routine ones, never "
    "the failures or the unmet requirements.\n\n"
    "Do not copy catalogues, menus or listings into either section. Output the "
    "two sections and nothing else.")

UPDATE["ledger_keep"] = (UPDATE["ledger_tail"]
                         .replace("at most 15 words per value",
                                  "at most one line per row")
                         .replace("KEEP IT SHORT, or the ledger will be cut off and "
                                  "the end of it lost: at",
                                  "Keep it to at"))

# browser-use also compacts its own notes periodically, collapsing everything
# older than the last few entries into one block. Quoted behaviour, not text:
# MessageCompactionSettings(compact_every_n_steps=25, keep_last_items=6).
COMPACT = ("You are a browser agent whose record has grown too long. Rewrite the "
           "entries below, keeping the most recent {keep} unchanged and collapsing "
           "everything before them into a single block headed "
           "`compacted_memory:` that preserves every value, selection, code and "
           "failure a later step could depend on.\n\nTASK\n{task}\n\n"
           "RECORD\n{state}\n\nOutput the rewritten record and nothing else.")

ACT = ("GOAL\n{task}\n\n{rules}\n\nMEMORY (kept by the agent in place of its history)\n"
       "{state}\n\n{rule}\nCURRENT PAGE\n{page}\n\nCLICKABLE ELEMENT IDS\n{els}\n\n"
       "Reply with the id of the element to click now, and nothing else.\n\nANSWER:")
PROBE = ("GOAL\n{task}\n\nMEMORY (kept by the agent in place of its history)\n{state}\n\n"
         "{rule}\nCURRENT PAGE\n{page}\n\nQUESTION\n{q}\n\nOPTIONS\n{opts}\n\n"
         "Reply with one option exactly as written, and nothing else.\n\nANSWER:")



for _m, _cfg in KNOBS.items():
    SCHEDULE[_m] = "ledger_window"
    LEDGER_BUDGET[_m] = _cfg.get("budget", LEDGER_BUDGET["ledger_events"])
    LEDGER_CAP[_m] = LEDGER_CAP["ledger_events"]
    LEDGER_ROWS[_m] = LEDGER_ROWS["ledger_events"]
    INIT[_m] = None
    UPDATE[_m] = UPDATE["ledger_events"]
# events only: the same fold without the field table
_ev = UPDATE["ledger_events"]
UPDATE["ledger_events_only"] = (_ev[:_ev.index("## LEDGER\n")] + _ev[_ev.index("## EVENTS\n"):]
                                ).replace("Write exactly two sections.", "Write exactly one section.") \
                                 .replace("Output the two sections and nothing else.", "Output the section and nothing else.") \
                                 .replace("Do not copy catalogues, menus or listings into either section.",
                                          "Do not copy catalogues, menus or listings into it.")

class Store:
    """prefix-hash -> state, persisted as jsonl, safe across threads.

    `path` is the one file this process appends to. `read` lists every file it
    loads first (default: just `path`) -- a task-sharded build appends to its
    own shard file and reads the others, see prefix_schedule.cache_paths.
    `dedup` turns on in-flight deduplication in compute(); off reproduces the
    old behaviour, where two threads reaching one uncached key both built it.
    """

    def __init__(self, path, read=None, dedup=True):
        self.path, self.lock, self.d = path, threading.Lock(), {}
        self.dedup, self.pending = dedup, {}
        for src in (read or [path]):
            if not os.path.exists(src):
                continue
            for n, line in enumerate(open(src), 1):
                try:
                    r = json.loads(line)
                    self.d[r["key"]] = r["state"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    # A network-filesystem EIO can leave one empty/partial
                    # append.  Ignore only that entry: its hash is absent from
                    # the cache and will be rebuilt from the preceding prefix.
                    print(f"cache {src}: skipping invalid line {n}",
                          file=sys.stderr, flush=True)

    def get(self, k):
        with self.lock:
            return self.d.get(k)

    def compute(self, k, fn):
        """The state under key k: cached, else AWAITED if another thread is
        already computing it, else computed here by fn() and stored.

        The wait is the whole point. Before it, a key was only visible once
        DONE, so every thread that reached a shared prefix while it was being
        built built it again -- a wasted call each, and a second state for the
        same key that continuous batching need not reproduce bit for bit. If
        the thread computing a key fails, a waiter takes the key over and
        computes it itself, exactly as it would have without the wait.
        """
        while True:
            with self.lock:
                if k in self.d:
                    return self.d[k]
                ev = self.pending.get(k) if self.dedup else None
                if ev is None:
                    ev = threading.Event()
                    if self.dedup:
                        self.pending[k] = ev
                    break
            ev.wait()
        try:
            v = fn()
            self.put(k, v)
            return v
        finally:
            with self.lock:
                if self.pending.get(k) is ev:
                    del self.pending[k]
            ev.set()

    def put(self, k, v):
        with self.lock:
            if k not in self.d:
                self.d[k] = v
                with open(self.path, "a") as fh:
                    fh.write(json.dumps({"key": k, "state": v}) + "\n")


class StateFailure(Exception):
    """The writer produced something that must not be cached as a state."""


# ---------------------------------------------------------------- Magentic-One, dynamic
#
# Magentic-One-style task ledger (paper row "Magentic-One-style ledger"). The
# orchestrator keeps a TASK LEDGER -- a facts sheet and a plan -- and reads it
# together with the whole message thread. On re-planning it updates the facts,
# then the plan, in one conversation that follows the thread, then CLEARS the
# thread and re-enters with the new ledger as the thread's first message
# (autogen _magentic_one_orchestrator.py: handle_start, _update_task_ledger,
# _reenter_outer_loop). That is exactly the state built here.
#
# Two deviations, both forced:
#   * TRIGGER. The real one is a stall (n_stalls >= max_stalls), and our
#     histories never stall (0.0 per arm, measured), which is why `magentic`
#     above never revises its sheet. Here re-planning fires when the thread
#     outgrows MAGENTIC_TRIGGER, the budget ReSum and MemGPT use -- the one point
#     at which the real system would have to clear its thread anyway.
#   * WORDING. The two update prompts open with stall language ("aren't making
#     as much progress", "what went wrong on this last run"). Overflow is not a
#     failure, so those clauses are removed; everything else is verbatim from
#     autogen _prompts.py. {task} carries the rules, as every method's does.
# Omitted: the per-step progress ledger. It picks the next speaker and counts
# stalls; it carries nothing forward, and its stall count never trips here.
MAGENTIC_TRIGGER = 4000
MAGENTIC_FACTS_CAP = 1500
MAGENTIC_PLAN_CAP = 600
MAGENTIC_TEAM = "Agent: sees the current screen and takes one action per step."

M1_FACTS = """Below I will present you a request. Before we begin addressing the request, please answer the following pre-survey to the best of your ability. Keep in mind that you are Ken Jennings-level with trivia, and Mensa-level with puzzles, so there should be a deep well to draw from.

Here is the request:

{task}

Here is the pre-survey:

    1. Please list any specific facts or figures that are GIVEN in the request itself. It is possible that there are none.
    2. Please list any facts that may need to be looked up, and WHERE SPECIFICALLY they might be found. In some cases, authoritative sources are mentioned in the request itself.
    3. Please list any facts that may need to be derived (e.g., via logical deduction, simulation, or computation)
    4. Please list any facts that are recalled from memory, hunches, well-reasoned guesses, etc.

When answering this survey, keep in mind that "facts" will typically be specific names, dates, statistics, etc. Your answer should use headings:

    1. GIVEN OR VERIFIED FACTS
    2. FACTS TO LOOK UP
    3. FACTS TO DERIVE
    4. EDUCATED GUESSES

DO NOT include any other headings or sections in your response. DO NOT list next steps or plans until asked to do so.
"""

M1_PLAN = """Fantastic. To address this request we have assembled the following team:

{team}

Based on the team composition, and known and unknown facts, please devise a short bullet-point plan for addressing the original request. Remember, there is no requirement to involve all team members -- a team member's particular expertise may not be needed for this task."""

M1_FULL = """
We are working to address the following user request:

{task}


To answer this request we have assembled the following team:

{team}


Here is an initial fact sheet to consider:

{facts}


Here is the plan to follow as best as possible:

{plan}
"""

# verbatim minus "It's clear we aren't making as much progress as we would
# like, but"
M1_FACTS_UPDATE = """As a reminder, we are working to solve the following task:

{task}

We may have learned something new. Please rewrite the following fact sheet, updating it to include anything new we have learned that may be helpful. Example edits can include (but are not limited to) adding new guesses, moving educated guesses to verified facts if appropriate, etc. Updates may be made to any section of the fact sheet, and more than one section of the fact sheet can be edited. This is an especially good time to update educated guesses, so please at least add or update one educated guess or hunch, and explain your reasoning.

Here is the old fact sheet:

{facts}
"""

# verbatim minus "briefly explain what went wrong on this last run (the root
# cause of the failure), and then"
M1_PLAN_UPDATE = """Please come up with a new plan that takes steps and/or includes hints to overcome prior challenges and especially avoids repeating the same mistakes. As before, the new plan should be concise, be expressed in bullet-point form, and consider the following team composition (do not involve any other outside people since we cannot contact anyone else):

{team}
"""

SCHEDULE["magentic_dyn"] = "replan_budget"
INIT["magentic_dyn"] = None            # built by _m1_init, two calls
UPDATE["magentic_dyn"] = M1_FACTS_UPDATE


def _m1_task(task, rules):
    return f"{task}\n\n{rules}".strip()


def _m1_ledger(task, rules, facts, plan):
    """The ledger message the orchestrator opens every thread with."""
    return M1_FULL.format(task=_m1_task(task, rules), team=MAGENTIC_TEAM,
                          facts=facts, plan=plan).strip()


def _m1_guard(msgs, case):
    for m in msgs:
        assert case["question"] not in m["content"]      # never sees the probe


def _m1_init(client, task, rules, case):
    """handle_start: facts pre-survey, then the plan, in one conversation."""
    msgs = [{"role": "user", "content": M1_FACTS.format(task=_m1_task(task, rules))}]
    _m1_guard(msgs, case)
    facts = _gen(client, msgs, MAGENTIC_FACTS_CAP)
    msgs += [{"role": "assistant", "content": facts},
             {"role": "user", "content": M1_PLAN.format(team=MAGENTIC_TEAM)}]
    _m1_guard(msgs, case)
    plan = _gen(client, msgs, MAGENTIC_PLAN_CAP)
    return json.dumps({"facts": facts, "plan": plan,
                       "ledger": _m1_ledger(task, rules, facts, plan), "thread": ""})


def _m1_replan(client, task, rules, st, case):
    """_update_task_ledger then _reenter_outer_loop: the thread (the ledger
    message, then every step since) is the context for both updates; then the
    thread is cleared and the new ledger opens the next one."""
    msgs = [{"role": "assistant", "content": st["ledger"]},
            {"role": "user", "content": st["thread"]},
            {"role": "user", "content": M1_FACTS_UPDATE.format(
                task=_m1_task(task, rules), facts=st["facts"])}]
    _m1_guard(msgs, case)
    facts = _gen(client, msgs, MAGENTIC_FACTS_CAP)
    msgs += [{"role": "assistant", "content": facts},
             {"role": "user", "content": M1_PLAN_UPDATE.format(team=MAGENTIC_TEAM)}]
    _m1_guard(msgs, case)
    plan = _gen(client, msgs, MAGENTIC_PLAN_CAP)
    return {"facts": facts, "plan": plan,
            "ledger": _m1_ledger(task, rules, facts, plan), "thread": ""}


def _gen(client, prompt, max_tokens=None):
    """One state-building call, with the model's thinking switched OFF.

    The reader and the writer want opposite things from this model. The L1
    reader REASONS -- without it Qwen3.5 answers at chance, because it is a
    thinking model being asked for a single constrained token. The writer must
    not: it is producing a state, not deliberating about one, and with thinking
    on the reasoning is emitted as ordinary content ("Thinking Process:\n\n1.
    **Analyze the Request:** ...") which then consumes the whole
    MAX_STATE_TOKENS budget and truncates the state it was supposed to write.
    Every memory method would have been scored on a mangled state.
    """
    payload = {
        "model": client.model, "messages": (prompt if isinstance(prompt, list)
                      else [{"role": "user", "content": prompt}]),
        "temperature": 0,
        "max_tokens": (max_tokens or MAX_STATE_TOKENS) + THINK_BUDGET}
    if SEND_NO_THINK:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    r = _post(f"{client.base}/chat/completions", payload, client.timeout)
    out = (r["choices"][0]["message"]["content"] or "").strip()
    # A THINKING writer can spend the whole budget reasoning and emit no state at
    # all: finish_reason "length" with empty content. Measured on
    # Qwen3-30B-A3B-Thinking, this killed 15 builds (resum, acon, ledger_check --
    # the methods that summarise a long transcript under the default 400-token
    # cap) before the retry below existed. Give it one more pass with room to
    # finish rather than losing the condition; the state itself is still capped
    # by the prompt, so this buys thinking room, not a bigger state.
    # Retry on ANY empty answer, not just a "length" finish. Measured on
    # Qwen3-30B-A3B-Thinking over railplan (the longest trajectories): a writer
    # can run out of budget mid-thought AND can stop cleanly having emitted only
    # thinking, and the second case reports finish_reason "stop", so keying the
    # retry on "length" missed it and lost the condition anyway.
    base = max_tokens or MAX_STATE_TOKENS
    for extra in (4 * max(THINK_BUDGET, 2048), 10 * max(THINK_BUDGET, 2048)):
        if out:
            break
        payload["max_tokens"] = base + extra
        r = _post(f"{client.base}/chat/completions", payload, client.timeout)
        out = (r["choices"][0]["message"]["content"] or "").strip()
    # An empty state is never a legitimate answer here, and storing one poisons
    # the cache for every later step that builds on it -- the prefix hash makes
    # the empty state the starting point of the rest of the trajectory. Fail on
    # the call instead, where it is still attributable.
    if not out:
        raise StateFailure("the writer returned an empty state")
    if "Thinking Process:" in out or "<think>" in out:
        raise StateFailure(f"thinking leaked into the state despite "
                           f"enable_thinking=False: {out[:120]!r}")
    return out


def _est_tokens(text):
    """Cheap estimate. This gates a SCHEDULE, not the truncation guard, so an
    approximation is fine here; the guard itself still uses /tokenize."""
    return len(text) // 3


def _step_text(s):
    return f"> {s['action']}\n\n{s['text']}"


def _advance(client, method, sched, state, s, task, rules, case, n):
    """One step's effect on the state, under this method's own schedule."""
    if sched == "init_only":
        # Magentic-One, as published. The orchestrator revises the facts sheet
        # ONLY on a stall:
        #     if self._n_stalls >= self._max_stalls:
        #         await self._update_task_ledger(cancellation_token)
        # and a successful trajectory does not stall -- measured here at a mean
        # of 0.0 stalls per arm over the released 500. So the sheet is written
        # once, from the request alone, before any page is seen, and is never
        # revised again.
        #
        # This will score badly, and that is the finding, not a bug: on a
        # trajectory that never stalls, the state Magentic-One carries to a
        # decision is only what was inferable from the task statement. Running
        # it per step instead would be a different method with the same name.
        return state
    if sched == "replan_budget":
        # Magentic-One-style: the step joins the thread; when the thread
        # outgrows the budget, update facts and plan from it, then clear it.
        st = json.loads(state)
        st["thread"] = (st["thread"] + "\n\n" + _step_text(s)).strip()
        if _est_tokens(st["thread"]) > MAGENTIC_TRIGGER:
            st = _m1_replan(client, task, rules, st, case)
        return json.dumps(st)
    if sched == "budget":
        # ReSum: fold the previous summary together with newly accumulated steps
        # Keep the existing raw-tail trigger for a controlled baseline correction
        st = json.loads(state)
        st["tail"] = (st["tail"] + "\n\n" + _step_text(s)).strip()
        if _est_tokens(st["tail"]) > RESUM_TRIGGER:
            history = st["tail"]
            if st["summary"]:
                history = ("Last Summary\n" + st["summary"] +
                           "\n\nNew Conversation History\n" + history)
            prompt = UPDATE[method].format(task=task, state=history)
            if st["summary"]:
                prompt += "\nCombine relevant previous and new information in one updated summary."
            assert case["question"] not in prompt      # never sees the probe
            st["summary"] = _gen(client, prompt)
            st["tail"] = ""
        return json.dumps(st)

    if sched == "ledger_budget":
        # OURS v3: append the step raw; fold the batch into the ledger only when
        # ledger + tail crosses this configuration's budget. The fold is the only
        # LLM call, so a mean trajectory costs about two, not forty-six.
        st = json.loads(state)
        st["tail"] = (st["tail"] + "\n\n" + _step_text(s)).strip()
        if _est_tokens(st["ledger"] + st["tail"]) > LEDGER_BUDGET[method]:
            rows = LEDGER_ROWS[method]
            prompt = UPDATE[method].format(task=task, rules=rules,
                                           state=st["ledger"] or "(empty)",
                                           rule=RULE, page=st["tail"], rows=rows)
            assert case["question"] not in prompt
            st["ledger"] = _gen(client, prompt, LEDGER_CAP[method])
            st["tail"] = ""
        return json.dumps(st)

    if sched == "ledger_window":
        # OURS v4: as ledger_budget, but the tail is a list of steps and the fold
        # keeps the last KEEP_LAST of them, so the state does not drop to the
        # ledger alone the moment it folds.
        st = json.loads(state)
        st["steps"].append(_step_text(s))
        if _est_tokens(st["ledger"] + "\n\n".join(st["steps"])) > LEDGER_BUDGET[method]:
            prompt = UPDATE[method].format(task=task, rules=rules,
                                           state=st["ledger"] or "(empty)", rule=RULE,
                                           page="\n\n".join(st["steps"]),
                                           rows=LEDGER_ROWS[method])
            assert case["question"] not in prompt
            st["ledger"] = _gen(client, prompt, LEDGER_CAP[method])
            k = KEEP.get(method, KEEP_LAST)
            st["steps"] = st["steps"][-k:] if k else []
        return json.dumps(st)

    if sched == "acon_budget":
        # Same shape as ReSum's trigger, with ACON's difference: the previous
        # summary is an INPUT to the next compression rather than being reset,
        # so the state accretes rather than restarting from (task, summary).
        st = json.loads(state)
        st["tail"] = (st["tail"] + "\n\n" + _step_text(s)).strip()
        if _est_tokens(st["summary"] + st["tail"]) > ACON_T_HIST:
            prompt = UPDATE[method].format(task=task, rules=rules,
                                           state=st["summary"] or "(none)",
                                           rule=RULE, action="(batch of steps)",
                                           page=st["tail"])
            assert case["question"] not in prompt
            st["summary"] = _gen(client, prompt)
            st["tail"] = ""
        return json.dumps(st)

    prompt = UPDATE[method].format(task=task, rules=rules, state=state, rule=RULE,
                                   action=s["action"], page=s["text"])
    assert case["question"] not in prompt              # never sees the probe
    out = _gen(client, prompt)
    if method == "browseruse" and n % BROWSERUSE_COMPACT_EVERY == 0:
        # browser-use collapses its own older notes periodically
        out = _gen(client, COMPACT.format(task=task, state=out, keep=6))
    return out


def _render(method, sched, state):
    """The state as the decision prompt will see it."""
    if sched == "ledger_budget":
        st = json.loads(state)
        # the ledger, then whatever has arrived since the last fold, still raw
        return ((st["ledger"] + "\n\n" + st["tail"]).strip() or "(empty)")
    if sched == "ledger_window":
        st = json.loads(state)
        return ((st["ledger"] + "\n\n" + "\n\n".join(st["steps"])).strip() or "(empty)")
    if sched == "acon_budget":
        st = json.loads(state)
        # what ACON carries: the compressed history, plus whatever has arrived
        # since the last compression and is still below the threshold
        return ((st["summary"] + "\n\n" + st["tail"]).strip()
                or "(empty)")
    if sched == "replan_budget":
        st = json.loads(state)
        return (st["ledger"] + "\n\n" + st["thread"]).strip()
    if sched != "budget":
        return state
    st = json.loads(state)
    if not st["summary"]:
        return st["tail"] or "(empty)"
    # what ReSum carries forward: the summary, plus the raw turns since the reset
    return (st["summary"] + ("\n\n" + st["tail"] if st["tail"] else "")).strip()


def stream(client, store, method, case, steps):
    """The saved state after these steps, computed only where not cached."""
    task, rules = case["task"], case["rules"]
    sched = SCHEDULE.get(method, "step")
    # The key must cover EVERYTHING the prompts read, or two cases that differ
    # only in an uncovered field would silently share a state. `rules` is read by
    # every per-step prompt and was missing: harmless today, because rules are a
    # function of task across all 500 released cases (checked: zero tasks carry
    # two rule sets), but it is one new case away from being a real fault, and a
    # wrong shared state is invisible once written.
    # The empty default must hash EXACTLY as before the tag existed, or every
    # state already on disk is orphaned and silently rebuilt.
    _k = f"{method}|{task}|{rules}"
    tag = _state_tag(method)
    h = hashlib.sha256((f"{tag}|{_k}" if tag else _k).encode())
    key0 = h.hexdigest()

    def init():
        if sched == "replan_budget":
            return _m1_init(client, task, rules, case)
        if INIT[method]:
            return _gen(client, INIT[method].format(task=task, rules=rules))
        if sched == "ledger_budget":
            return json.dumps({"ledger": "", "tail": ""})
        if sched == "ledger_window":
            return json.dumps({"ledger": "", "steps": []})
        if sched in ("budget", "acon_budget"):
            # both carry {summary, tail}; they differ in what a trigger does
            return json.dumps({"summary": "", "tail": ""})
        return "(empty)"
    # compute(): cached, or awaited while another thread builds it, or built here
    state = store.compute(key0, init)
    for n, s in enumerate(steps, 1):
        h.update(json.dumps([s["action"], s["text"]]).encode())
        state = store.compute(h.hexdigest(), lambda prev=state, s=s, n=n: _advance(
            client, method, sched, prev, s, task, rules, case, n))
    return _render(method, sched, state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--method", required=True, choices=sorted(UPDATE))
    ap.add_argument("--workers", type=int, default=None,
                    help=f"concurrent calls in total (default {ps.WORKERS_PER_SERVER} "
                         f"per --base-url)")
    ap.add_argument("--base-url", default="http://localhost:8002/v1",
                    help="one URL, or a comma-separated list: tasks are spread "
                         "over them round-robin")
    ap.add_argument("--model", default="qwen35")
    ap.add_argument("--schedule", choices=ps.SCHEDULES, default=ps.DEFAULT_SCHEDULE,
                    help="work order; see prefix_schedule.py. Changes the call "
                         "count, never a state")
    ap.add_argument("--shard", default=None, metavar="I/N",
                    help="build only task-disjoint shard I of N into its own cache "
                         "file and write no prompts; a later unsharded run reads "
                         "every shard's cache and writes the prompt files")
    a = ap.parse_args()
    cases = read_jsonl(f"{a.prefix}_mem.jsonl")
    os.makedirs("states", exist_ok=True)
    tag = _state_tag(a.method)
    suffix = f"_{tag}" if tag else ""
    main_cache = f"states/{a.prefix}_{a.method}{suffix}.jsonl"
    shard = ps.shard_suffix(a.shard)
    store = Store(main_cache[:-len(".jsonl")] + shard + ".jsonl",
                  read=ps.cache_paths(main_cache), dedup=a.schedule != "pair")
    urls = ps.split_urls(a.base_url)
    clients = [Client(u, a.model, int(os.environ.get("MERIDIAN_CLIENT_TIMEOUT", "1800"))) for u in urls]
    workers = a.workers or ps.default_workers(len(urls))
    todo = ps.shard_cases(cases, a.shard)

    def one_arm(c, t, client):
        return stream(client, store, a.method, c, c["arms"][t])

    def progress(n, total):
        if n % 10 == 0 or n == total:
            print(f"  states {n}/{total}  (cache {len(store.d)})", flush=True)

    states = ps.build(todo, one_arm, clients, workers, a.schedule, progress)
    if shard:
        open(ps.done_marker(main_cache, a.shard), "w").close()
        print(f"built shard {a.shard}: {len(todo)}/{len(cases)} cases -> "
              f"{store.path} ({len(store.d)} cached states); prompts are written "
              f"by the unsharded run")
        return

    # The prompts a state produces belong to the actor that wrote it. Without
    # the tag here a second actor overwrites the first one's arms/probes files
    # in place, and the old results can never be reproduced from them again.
    out = f"{a.prefix}_{a.method}{suffix}"
    pairs = {p["pair_id"]: p for p in read_jsonl(f"{a.prefix}_pairs.jsonl")}
    with open(f"{out}_pairs.jsonl", "w") as fp, open(f"{out}_arms.jsonl", "w") as fa, \
            open(f"{out}_probes.jsonl", "w") as fq:
        for c in cases:
            pid = c["pair_id"]
            fp.write(json.dumps({**pairs[pid], "memory": a.method}, sort_keys=True) + "\n")
            for t, st in zip("AB", states[pid]):
                els = "\n".join(f"  {e}" for e in c["action_set"])
                fa.write(json.dumps({
                    "arm_id": f"{pid}{t}", "pair_id": pid, "arm": t,
                    "prompt": ACT.format(task=c["task"], rules=c["rules"], state=st, rule=RULE,
                                         page=c["decision_text"], els=els),
                    "action_set": c["action_set"],
                    "correct": c["answers_a"] if t == "A" else c["answers_b"],
                    "state": st}, sort_keys=True) + "\n")
                fq.write(json.dumps({
                    "arm_id": f"{pid}{t}P", "pair_id": pid, "arm": t,
                    "prompt": PROBE.format(task=c["task"], state=st, rule=RULE,
                                           page=c["decision_text"], q=c["question"],
                                           opts="\n".join(f"  {o}" for o in c["choices"])),
                    "action_set": c["choices"],
                    "correct": [c["label_a"] if t == "A" else c["label_b"]]},
                    sort_keys=True) + "\n")
    print(f"wrote {out}_{{pairs,arms,probes}}.jsonl from {len(store.d)} cached states")


if __name__ == "__main__":
    main()
