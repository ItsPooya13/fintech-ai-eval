"""
Fintech AI Evaluation Experiment (Configuration A: Baseline vs Configuration B: Tool-Augmented)
Model: Qwen/Qwen2.5-7B-Instruct (4-bit quantized, designed for free Google Colab T4 GPU)

v2 Improvements:
- Robust tool-call parser: catches both <tool_call>...</tool_call> and raw JSON {"name": "calculator", ...}
  even when the model omits the opening tag or emits stray prefix characters.
- Clearer tool-use instruction in Config B so the model invokes `calculator` instead of mental math.
- `--rerun-b-only <path_to_existing_jsonl>` option to preserve valid Config A results and only re-run Config B.
"""

import argparse
import ast
import json
import operator
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


# ==========================================
# 1. Safe Local Calculator (AST-based)
# ==========================================
ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}

ALLOWED_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

PERSIAN_ARABIC_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in ALLOWED_BIN_OPS:
            raise ValueError(f"Unsupported binary operator: {op_type.__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if op_type is ast.Pow and abs(right) > 100:
            raise ValueError("Exponent too large (max abs exponent is 100)")
        return ALLOWED_BIN_OPS[op_type](left, right)
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in ALLOWED_UNARY_OPS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        return ALLOWED_UNARY_OPS[op_type](_eval_ast_node(node.operand))
    raise ValueError(f"Disallowed syntax element: {type(node).__name__}")


def safe_calculator(expression: Any) -> Dict[str, Any]:
    """Safely evaluate a basic arithmetic expression using AST."""
    if not isinstance(expression, str) or not expression.strip():
        return {
            "status": "error",
            "expression": expression,
            "result": None,
            "error": "Expression must be a non-empty string.",
        }

    cleaned = expression.strip().translate(PERSIAN_ARABIC_DIGITS)
    cleaned = cleaned.replace("×", "*").replace("÷", "/").replace("−", "-")
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)

    if len(cleaned) > 300:
        return {
            "status": "error",
            "expression": expression,
            "result": None,
            "error": "Expression exceeds maximum allowed length (300 chars).",
        }

    try:
        tree = ast.parse(cleaned, mode="eval")
        val = _eval_ast_node(tree)
        if val != val or val in (float("inf"), float("-inf")):
            raise ValueError("Result is NaN or infinite.")
        return {
            "status": "ok",
            "expression": cleaned,
            "result": round(val, 6),
            "error": None,
        }
    except ZeroDivisionError:
        return {
            "status": "error",
            "expression": cleaned,
            "result": None,
            "error": "Division by zero is undefined.",
        }
    except Exception as exc:
        return {
            "status": "error",
            "expression": cleaned,
            "result": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_calculator_tests() -> bool:
    """Verify normal execution, math errors, and invalid/unsafe inputs (Task Requirement #5)."""
    test_cases = [
        ("Normal growth %", "(8471873363 - 5591495065) / 5591495065 * 100", "ok"),
        ("Persian digits + commas", "(۱,۱۷۱,۸۳۴,۳۵۹ / ۸,۴۷۱,۸۷۳,۳۶۳) * ۱۰۰", "ok"),
        ("Negative equity D/E", "11341834 / (-574341)", "ok"),
        ("Division by zero", "100 / 0", "error"),
        ("Syntax error", "100 + * 5", "error"),
        ("Empty input", "", "error"),
        ("Unsafe code injection", "__import__('os').system('echo hacked')", "error"),
        ("Huge exponent DoS", "10 ** 10000", "error"),
    ]
    print("=== Running Safe Calculator Unit Tests ===")
    all_passed = True
    for name, expr, expected_status in test_cases:
        out = safe_calculator(expr)
        passed = out["status"] == expected_status
        all_passed = all_passed and passed
        mark = "PASS" if passed else "FAIL"
        print(f"[{mark}] {name}: expr={expr!r} -> status={out['status']}, result={out['result']}, error={out['error']}")
    print(f"=== Calculator Tests Overall: {'ALL PASSED' if all_passed else 'FAILED'} ===\n")
    return all_passed


# ==========================================
# 2. Prompt & Tool Definitions
# ==========================================
SYSTEM_PROMPT = (
    "شما یک دستیار دقیق تحلیل صورت‌های مالی هستید. فقط و فقط بر اساس «قطعه سند» ارائه‌شده به سوال پاسخ دهید.\n"
    "قواعد الزامی پاسخ‌دهی:\n"
    "1. عدد دقیق، واحد ارقام (مثلاً میلیون ریال، ریال، میلیارد ریال، میلیون دلار یا درصد)، دوره گزارش و استناد به جدول/ردیف سند را ذکر کنید.\n"
    "2. اگر داده درخواستی در سند وجود ندارد، خانه آن خالی است، دوره سند با دوره سوال متفاوت است، یا عدد موجود صرفاً «برآورد» است و نه «واقعی»، این موضوع را صریح اعلام کنید و هرگز عدد نسازید.\n"
    "3. اگر سوال مبهم است (مثلاً بین تلفیقی و جداگانه مشخص نکرده)، هر دو مقدار را با تفکیک دقیق گزارش دهید.\n"
    "4. در محاسبات منفی (مثل زیان یا حقوق مالکانه منفی) علامت منفی را حفظ کنید و در صورت لزوم هشدار تحلیلی بدهید.\n"
    "5. پاسخ را کوتاه، دقیق و به زبان فارسی بنویسید."
)

SYSTEM_PROMPT_B_ADDON = (
    "\n6. قانون مهم ابزار: برای هرگونه محاسبه ریاضی (جمع، تفریق، ضرب، تقسیم، درصد تغییر یا نسبت مالی) "
    "به هیچ وجه ذهنی حساب نکنید؛ حتماً ابزار `calculator` را با یک عبارت ریاضی معتبر (فقط یک عبارت در هر فراخوانی، بدون ویرگول بین دو عبارت) صدا بزنید و پس از دریافت خروجی، پاسخ نهایی را بنویسید."
)

CALCULATOR_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "MANDATORY safe local arithmetic calculator for ANY financial calculation "
                "(addition, subtraction, multiplication, division, percentages, ratios). "
                "Do NOT compute math mentally. Always call this tool with ONE valid arithmetic expression."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": (
                            "A single valid arithmetic expression using standard numbers and operators (+, -, *, /, parentheses). "
                            "Example: '(8471873363 - 5591495065) / 5591495065 * 100'"
                        ),
                    }
                },
                "required": ["expression"],
            },
        },
    }
]


def build_user_prompt(item: Dict[str, Any]) -> str:
    return (
        f"شناسه سند و محل شاهد: {item.get('doc_id_and_location', 'نامشخص')}\n"
        f"دوره سند: {item.get('period', 'نامشخص')}\n"
        f"قطعه سند:\n{item['context']}\n\n"
        f"سوال:\n{item['question']}"
    )


def parse_tool_calls(text: str) -> List[Tuple[str, Optional[Dict[str, Any]], Optional[str]]]:
    """
    Robustly extract tool calls from Qwen2.5 output:
    1) Standard <tool_call>...</tool_call> blocks
    2) Fallback: raw JSON objects containing "name" and "arguments" (even if tags are missing/malformed)
    """
    parsed: List[Tuple[str, Optional[Dict[str, Any]], Optional[str]]] = []

    # Strategy 1: Standard <tool_call>...</tool_call>
    matches = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.DOTALL)
    if matches:
        for raw_block in matches:
            try:
                obj = json.loads(raw_block)
                parsed.append((raw_block, obj, None))
            except json.JSONDecodeError as exc:
                parsed.append((raw_block, None, f"JSONDecodeError: {exc}"))
        return parsed

    # Strategy 2: Fallback JSONDecoder scan for {"name": ..., "arguments": ...}
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(text):
        start = text.find("{", idx)
        if start == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, start)
            if isinstance(obj, dict) and "name" in obj and "arguments" in obj:
                parsed.append((text[start:end], obj, None))
                idx = end
                continue
        except json.JSONDecodeError:
            pass
        idx = start + 1

    return parsed


# ==========================================
# 3. Model Loading & Inference (Qwen2.5-7B)
# ==========================================
def load_model_and_tokenizer(model_id: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print(f"Loading model: {model_id} (4-bit NF4 quantization)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.eval()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Model loaded successfully on: {gpu_name}")
    return model, tokenizer, gpu_name


def generate_reply(
    model,
    tokenizer,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    max_new_tokens: int = 512,
) -> Tuple[str, int, int]:
    import torch

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)
    input_tokens = int(inputs["input_ids"].shape[1])

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = outputs[0][input_tokens:]
    output_tokens = int(generated_ids.shape[0])
    reply_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return reply_text, input_tokens, output_tokens


def run_config_A(model, tokenizer, item: Dict[str, Any], max_new_tokens: int) -> Dict[str, Any]:
    """Configuration A: Baseline (No tools)."""
    t0 = time.perf_counter()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(item)},
    ]
    try:
        answer, in_tok, out_tok = generate_reply(
            model, tokenizer, messages, tools=None, max_new_tokens=max_new_tokens
        )
        latency = round(time.perf_counter() - t0, 3)
        return {
            "status": "ok",
            "answer": answer,
            "latency_sec": latency,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "error": None,
        }
    except Exception as exc:
        latency = round(time.perf_counter() - t0, 3)
        return {
            "status": "error",
            "answer": None,
            "latency_sec": latency,
            "input_tokens": 0,
            "output_tokens": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_config_B(
    model, tokenizer, item: Dict[str, Any], max_new_tokens: int, max_tool_steps: int = 3
) -> Dict[str, Any]:
    """Configuration B: Tool-Augmented (Same model + local AST calculator)."""
    t0 = time.perf_counter()
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT + SYSTEM_PROMPT_B_ADDON},
        {"role": "user", "content": build_user_prompt(item)},
    ]
    tool_logs: List[Dict[str, Any]] = []
    total_in_tok = 0
    total_out_tok = 0

    try:
        final_answer = ""
        for step in range(1, max_tool_steps + 1):
            reply, in_tok, out_tok = generate_reply(
                model,
                tokenizer,
                messages,
                tools=CALCULATOR_TOOL_SCHEMA,
                max_new_tokens=max_new_tokens,
            )
            total_in_tok += in_tok
            total_out_tok += out_tok

            calls = parse_tool_calls(reply)
            if not calls:
                final_answer = reply
                break

            messages.append({"role": "assistant", "content": reply})

            for raw_block, call_obj, parse_err in calls:
                if parse_err or not isinstance(call_obj, dict):
                    log_entry = {
                        "step": step,
                        "tool_name": "unknown",
                        "tool_input": raw_block,
                        "tool_output": None,
                        "status": "parse_error",
                        "error": parse_err or "Invalid tool call JSON object",
                    }
                    tool_logs.append(log_entry)
                    messages.append({
                        "role": "tool",
                        "name": "calculator",
                        "content": json.dumps({"status": "error", "error": log_entry["error"]}, ensure_ascii=False),
                    })
                    continue

                tool_name = call_obj.get("name", "")
                tool_args = call_obj.get("arguments", {})

                if tool_name != "calculator":
                    log_entry = {
                        "step": step,
                        "tool_name": tool_name,
                        "tool_input": tool_args,
                        "tool_output": None,
                        "status": "unknown_tool",
                        "error": f"Tool '{tool_name}' is not available. Only 'calculator' is allowed.",
                    }
                    tool_logs.append(log_entry)
                    messages.append({
                        "role": "tool",
                        "name": tool_name or "unknown",
                        "content": json.dumps({"status": "error", "error": log_entry["error"]}, ensure_ascii=False),
                    })
                    continue

                expr = tool_args.get("expression") if isinstance(tool_args, dict) else None
                calc_res = safe_calculator(expr)
                log_entry = {
                    "step": step,
                    "tool_name": "calculator",
                    "tool_input": {"expression": expr},
                    "tool_output": calc_res["result"],
                    "status": calc_res["status"],
                    "error": calc_res["error"],
                }
                tool_logs.append(log_entry)
                messages.append({
                    "role": "tool",
                    "name": "calculator",
                    "content": json.dumps(calc_res, ensure_ascii=False),
                })
        else:
            final_answer = reply

        latency = round(time.perf_counter() - t0, 3)
        return {
            "status": "ok",
            "answer": final_answer,
            "latency_sec": latency,
            "input_tokens": total_in_tok,
            "output_tokens": total_out_tok,
            "num_tool_calls": len(tool_logs),
            "tool_calls": tool_logs,
            "error": None,
        }
    except Exception as exc:
        latency = round(time.perf_counter() - t0, 3)
        return {
            "status": "error",
            "answer": None,
            "latency_sec": latency,
            "input_tokens": total_in_tok,
            "output_tokens": total_out_tok,
            "num_tool_calls": len(tool_logs),
            "tool_calls": tool_logs,
            "error": f"{type(exc).__name__}: {exc}",
        }


# ==========================================
# 4. Main Runner with Instant Per-Question Saving
# ==========================================
def load_records_by_id(jsonl_path: str) -> Dict[str, Dict[str, Any]]:
    records = {}
    if not os.path.exists(jsonl_path):
        return records
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "id" in rec:
                    records[rec["id"]] = rec
            except json.JSONDecodeError:
                continue
    return records


def main():
    parser = argparse.ArgumentParser(description="Run Fintech AI Evaluation (Config A vs Config B)")
    parser.add_argument("--input", type=str, default="questions.json", help="Path to questions JSON file")
    parser.add_argument("--output", type=str, default="results_raw_v2.jsonl", help="Path to incremental JSONL output")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct", help="HuggingFace model ID")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Max tokens per generation")
    parser.add_argument("--resume", action="store_true", help="Skip question IDs already saved in --output")
    parser.add_argument(
        "--rerun-b-only",
        type=str,
        default=None,
        help="Path to previous JSONL file to reuse Config A results and only re-run Config B",
    )
    parser.add_argument("--test-calculator", action="store_true", help="Run calculator unit tests and exit")
    args = parser.parse_args()

    if args.test_calculator:
        ok = run_calculator_tests()
        raise SystemExit(0 if ok else 1)

    with open(args.input, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    existing_a_records = load_records_by_id(args.rerun_b_only) if args.rerun_b_only else {}
    completed_ids = set(load_records_by_id(args.output).keys()) if args.resume else set()
    if not args.resume and os.path.exists(args.output):
        os.remove(args.output)

    model, tokenizer, gpu_name = load_model_and_tokenizer(args.model)

    meta_path = os.path.splitext(args.output)[0] + "_metadata.json"
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model,
        "quantization": "4-bit NF4 (bitsandbytes, fp16 compute)",
        "decoding": "greedy (do_sample=False)",
        "max_new_tokens": args.max_new_tokens,
        "gpu": gpu_name,
        "input_file": args.input,
        "total_questions": len(dataset),
        "reused_config_A_from": args.rerun_b_only,
        "system_prompt_A": SYSTEM_PROMPT,
        "system_prompt_B": SYSTEM_PROMPT + SYSTEM_PROMPT_B_ADDON,
    }
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(metadata, mf, ensure_ascii=False, indent=2)

    print(f"\nStarting experiment on {len(dataset)} questions (already done: {len(completed_ids)})...")
    if args.rerun_b_only:
        print(f"Reusing Config A from: {args.rerun_b_only} (found {len(existing_a_records)} records)")
    print(f"Incremental output file: {args.output}\n")

    with open(args.output, "a", encoding="utf-8") as out_f:
        for idx, item in enumerate(dataset, start=1):
            qid = item["id"]
            if qid in completed_ids:
                print(f"[{idx}/{len(dataset)}] {qid} - already saved, skipping.")
                continue

            print(f"[{idx}/{len(dataset)}] Running {qid} ({item.get('type', '')})...")
            if qid in existing_a_records and "config_A" in existing_a_records[qid]:
                res_a = existing_a_records[qid]["config_A"]
            else:
                res_a = run_config_A(model, tokenizer, item, max_new_tokens=args.max_new_tokens)

            res_b = run_config_B(model, tokenizer, item, max_new_tokens=args.max_new_tokens)

            record = {
                "id": qid,
                "type": item.get("type"),
                "source": item.get("source"),
                "company": item.get("company"),
                "question": item["question"],
                "reference_answer": item["reference_answer"],
                "scoring_rule": item.get("scoring_rule"),
                "config_A": res_a,
                "config_B": res_b,
            }

            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()
            os.fsync(out_f.fileno())

            print(
                f"   -> Saved {qid} | A: {res_a['status']} ({res_a['latency_sec']}s) "
                f"| B: {res_b['status']} ({res_b['latency_sec']}s, tool_calls={res_b['num_tool_calls']})"
            )

    print(f"\nExperiment finished! Raw results saved to: {args.output}")
    print(f"Run metadata saved to: {meta_path}")


if __name__ == "__main__":
    main()
