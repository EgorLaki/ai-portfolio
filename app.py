from pathlib import Path
from functools import lru_cache
from urllib.request import Request, urlopen
from urllib.error import URLError
import json
import math
import gradio as gr

CHAT_MODEL = "qwen3:4b"
EMBED_MODEL = "bge-m3"
MIN_SIMILARITY = 0.45


def parse_instructions(text):
    instructions = []
    title = None
    body = []

    for line in text.splitlines():
        if line.startswith("## "):
            if title:
                instructions.append((title, "\n".join(body).strip()))
            title = line[3:].strip()
            body = []
        elif title:
            body.append(line)

    if title:
        instructions.append((title, "\n".join(body).strip()))

    return instructions


def load_instructions(path=None):
    source = Path(path) if path else Path(__file__).with_name("procedures.md")
    return parse_instructions(source.read_text(encoding="utf-8"))


def ollama_request(endpoint, payload):
    request = Request(
        f"http://localhost:11434{endpoint}",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


def get_embeddings(texts):
    result = ollama_request(
        "/api/embed",
        {"model": EMBED_MODEL, "input": texts},
    )
    return result["embeddings"]


@lru_cache(maxsize=8)
def prepare_knowledge_base(text):
    parsed_instructions = parse_instructions(text)
    if not parsed_instructions:
        raise ValueError(
            "В файле не найдены разделы. Каждый раздел начните с заголовка ## Название."
        )

    texts = [f"{title}\n{body}" for title, body in parsed_instructions]
    embeddings = get_embeddings(texts)
    if len(embeddings) != len(parsed_instructions):
        raise ValueError("Не удалось обработать все разделы файла инструкций.")

    return parsed_instructions, embeddings


def cosine_similarity(first, second):
    dot = sum(a * b for a, b in zip(first, second))
    first_length = math.sqrt(sum(value * value for value in first))
    second_length = math.sqrt(sum(value * value for value in second))

    if not first_length or not second_length:
        return 0.0

    return dot / (first_length * second_length)


DEFAULT_INSTRUCTIONS_TEXT = Path(__file__).with_name("procedures.md").read_text(
    encoding="utf-8"
)


def find_instruction(question, procedures_text=None):
    if not question or not question.strip():
        return None

    if procedures_text is None:
        procedures_text = DEFAULT_INSTRUCTIONS_TEXT

    selected_instructions, instruction_embeddings = prepare_knowledge_base(
        procedures_text
    )

    question_embedding = get_embeddings([question])[0]
    question_lower = question.lower()

    assembly_hint = any(
        word in question_lower
        for word in ("похож", "замен", "вместо отсутств", "аналог", "нужного товара нет")
    )
    damage_hint = any(
        word in question_lower
        for word in ("поврежд", "дефект", "треснул", "треснула", "слом", "царап", "брак")
    )

    matches = []

    for (title, body), document_embedding in zip(
        selected_instructions, instruction_embeddings
    ):
        score = cosine_similarity(question_embedding, document_embedding)
        ranking_score = score

        if title == "Сборка заказа" and assembly_hint:
            ranking_score += 0.20
        if title == "Повреждённый товар" and damage_hint:
            ranking_score += 0.20

        matches.append((ranking_score, score, title, body))

    _, score, title, body = max(matches)
    return title, body, score


def ask_model(question, title, instruction):
    prompt = (
        f"Вопрос пользователя: {question}\n\n"
        f"Инструкция «{title}»:\n{instruction}"
    )

    payload = {
        "model": CHAT_MODEL,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Ты помощник по учебным инструкциям склада. "
                    "Отвечай кратко по-русски и только на основании "
                    "переданной инструкции. Не придумывай правила. "
                    "Если ответа в инструкции нет, так и скажи."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }

    result = ollama_request("/api/chat", payload)
    return result["message"]["content"]


def respond(message, history, procedures_file=None):
    try:
        procedures_text = None
        if procedures_file:
            uploaded_path = Path(procedures_file)
            if uploaded_path.suffix.lower() != ".md":
                return "Загрузите файл инструкций в формате .md."
            if uploaded_path.stat().st_size > 100_000:
                return "Файл слишком большой. Максимальный размер — 100 КБ."
            procedures_text = uploaded_path.read_text(encoding="utf-8")

        result = find_instruction(message, procedures_text)

        if not result:
            return "Не нашёл подходящую инструкцию в базе."

        title, instruction, score = result

        if score < MIN_SIMILARITY:
            return "Не нашёл подходящую инструкцию в базе."

        answer = ask_model(message, title, instruction)
        quoted_instruction = "\n> ".join(instruction.splitlines())

        return (
            f"{answer}\n\n"
            f"Источник: {title} · сходство поиска: {score:.2f}\n\n"
            f"Основание — инструкция:\n> {quoted_instruction}"
        )

    except (OSError, UnicodeDecodeError):
        return "Не удалось прочитать файл инструкций. Сохраните его в кодировке UTF-8."
    except (URLError, TimeoutError, KeyError, json.JSONDecodeError):
        return "Не удалось связаться с Ollama. Проверь, что она запущена."
    except ValueError as error:
        return str(error)


def evaluate_search():
    cases_path = Path(__file__).with_name("eval_cases.json")
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if not cases:
        return "В наборе пока нет вопросов для проверки."

    passed = 0
    failures = []

    for case in cases:
        result = find_instruction(case["question"])
        if result:
            title, _, score = result
            predicted = title if score >= MIN_SIMILARITY else None
        else:
            score = 0.0
            predicted = None

        expected = case["expected_source"]
        if predicted == expected:
            passed += 1
        else:
            failures.append(
                f"- «{case['question']}» — ожидалось: "
                f"{expected or 'нет инструкции'}, получено: "
                f"{predicted or 'нет инструкции'} (сходство: {score:.2f})"
            )

    percent = passed / len(cases) * 100
    report = (
        f"### Результат: {passed}/{len(cases)} ({percent:.0f}%)\n\n"
        "Проверен выбор раздела или отказ от ответа на подготовленном "
        "учебном наборе. Генерация и достоверность ответов модели не оцениваются."
    )
    if failures:
        report += "\n\nОшибки:\n" + "\n".join(failures)
    return report


with gr.Blocks() as demo:
    gr.ChatInterface(
        fn=respond,
        title="Помощник по инструкциям склада",
        description="Отвечает по учебной базе или по загруженному Markdown-файлу.",
        additional_inputs=[
            gr.File(
                label="Файл инструкций (.md, необязательно)",
                file_types=[".md"],
                type="filepath",
            )
        ],
        additional_inputs_accordion=gr.Accordion(
            label="База инструкций", open=True
        ),
        examples=[
            ["Что делать, если при приемке не совпало количество?", None],
            ["Что делать с поврежденным товаром?", None],
            ["Можно ли заменить товар при сборке заказа?", None],
        ],
    )
    gr.Markdown("## Проверка качества поиска")
    gr.Markdown(
        "Проверяет встроенную базу на подготовленных вопросах из "
        "`eval_cases.json`. Загруженный файл и качество ответов модели "
        "в этой проверке не оцениваются."
    )
    check_button = gr.Button("Проверить качество поиска")
    evaluation_result = gr.Markdown()
    check_button.click(
        fn=evaluate_search,
        inputs=[],
        outputs=evaluation_result,
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False, inbrowser=True)
