import json
from pathlib import Path
from app import find_instruction, MIN_SIMILARITY

cases = json.loads(
    Path(__file__).with_name("eval_cases.json").read_text(encoding="utf-8")
)

passed = 0

for case in cases:
    result = find_instruction(case["question"])
    title, _, score = result

    predicted = title if score >= MIN_SIMILARITY else None
    expected = case["expected_source"]
    ok = predicted == expected

    if ok:
        passed += 1

    print(
        f"{'PASS' if ok else 'FAIL'} | сходство: {score:.2f} | "
        f"ожидалось: {expected or 'нет инструкции'} | "
        f"решение: {predicted or 'нет инструкции'} | "
        f"{case['question']}"
    )

percent = passed / len(cases) * 100
print(f"\nИтог поиска: {passed}/{len(cases)} ({percent:.0f}%)")