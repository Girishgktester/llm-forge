import os
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Dict, List, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI
from playwright.sync_api import sync_playwright
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval import evaluate
from playwright.sync_api import sync_playwright
import subprocess
import glob

load_dotenv()

llm = ChatOpenAI(model=os.getenv("LLM_MODEL", "gpt-6-luna"))


class TestCase(BaseModel):
    test_case_id: str
    title: str
    test_data: Dict[str, str]
    steps: List[str]
    expected_result: str
    actual_result: str = ""


class TestCases(BaseModel):
    test_cases: List[TestCase]


class TestState(TypedDict, total=False):
    input_file: str
    user_story: str
    output_file: str
    automated_output_file: str
    app_url: str
    analysis: str
    test_cases: str
    manual_attempts: int
    automation_attempts: int
    feedback: str
    decision: str

    relevancy_score: float | None
    relevancy_reason: str | None
    relevancy_pass: bool | None
    faithfulness_score: float | None
    faithfulness_reason: str | None
    faithfulness_pass: bool | None
    page_snapshot: str
    test_code: str
    run_result: str
    passed: bool


def docuemnt_loader(state: TestState):
    with open(state["input_file"], "r", encoding="utf-8") as file:
        document_text = file.read()
    return {"user_story": document_text}


def requirement_Analyzer(state: TestState):
    prompt = f"""
    Analyze the following user story or requirement document.
    Identify:
    - The main user goal and expected behavior
    - Missing or unclear acceptance criteria
    - Important boundary and edge cases
    Do not invent requirements. Clearly label any assumptions.
    Document:
    {state['user_story']}
    """
    response = llm.invoke(prompt)
    return {"analysis": response.content}


def testcase_generator(state: TestState):
    feedback = state.get("feedback", "").strip()
    if feedback:
        generation_instruction = f"""
        Regenerate the test cases based on this reviewer feedback:
        {feedback}
        Follow the requested changes, including adding scenarios when requested.
        """
    else:
        generation_instruction = """
        Generate exactly ONE test case for the highest-priority scenario.
        """

    prompt = f"""
    Generate manual test cases from the requirement analysis below.
    {generation_instruction}
    Do not invent requirements. Leave Actual Result blank for the tester.

    Return valid JSON in exactly this structure:
    {{
      "test_cases": [
        {{
          "test_case_id": "TC001",
          "title": "Verify successful login",
          "test_data": {{
            "username": "valid_user",
            "password": "valid_password"
          }},
          "steps": ["Navigate to login page", "Enter valid username"],
          "expected_result": "User should successfully log in",
          "actual_result": ""
        }}
      ]
    }}

    Requirement analysis:
    {state['analysis']}

    Reviewer feedback:
    {feedback}
    """
    response = llm.with_structured_output(TestCases, method="json_mode").invoke(prompt)
    test_cases_json = response.model_dump_json(indent=2)
    manual_attempts = state.get("manual_attempts", 0) + 1
    print(f"\nGenerated test cases (attempt {manual_attempts}/3):\n")
    print(test_cases_json)
    return {
        "test_cases": test_cases_json,
        "manual_attempts": manual_attempts,
    }


def validate_testcases(state: TestState):
    testcase = LLMTestCase(
        input=state["user_story"],
        actual_output=state["test_cases"],
        retrieval_context=[state["analysis"]],
    )

    evaluation_result = evaluate(
        test_cases=[testcase],
        metrics=[
            AnswerRelevancyMetric(
                threshold=0.7,
                model="gpt-6-luna",
                include_reason=True,
            ),
            FaithfulnessMetric(
                threshold=0.7,
                model="gpt-6-luna",
                include_reason=True,
            ),
        ],
    )

    metrics = evaluation_result.test_results[0].metrics_data
    relevancy_metric = metrics[0]
    faithfulness_metric = metrics[1]

    return {
        "relevancy_score": relevancy_metric.score,
        "relevancy_reason": relevancy_metric.reason,
        "relevancy_pass": relevancy_metric.success,
        "faithfulness_score": faithfulness_metric.score,
        "faithfulness_reason": faithfulness_metric.reason,
        "faithfulness_pass": faithfulness_metric.success,
    }


def human_review(state: TestState):
    userfeedback = interrupt("Enter approve/edit/reject and feedback")
    return {
        "decision": userfeedback["decision"],
        "feedback": userfeedback.get("feedback", ""),
        "approval": userfeedback["decision"] == "approve",
    }


def route(state: TestState):
    if state["decision"] == "approve":
        return "approved"
    if state["decision"] == "reject":
        return "rejected"
    if state["decision"] == "edit":
        if state.get("manual_attempts", 0) >= 3:
            return "rejected"
        return "edit"


def save_testcases(state: TestState):
    output_file = state["output_file"]
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as file:
        file.write(state["test_cases"])
    print(f"Approved test cases saved to: {output_file}")
    return {"output_file": output_file}


def read_page(state: TestState):
    print(f"Opening {state['app_url']} to read the real page elements")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        page = browser.new_page()
        page.goto(state["app_url"])
        snapshot = (
            f"Page title: {page.title()}\n" + page.locator("body").aria_snapshot()
        )
        browser.close()
    return {"page_snapshot": snapshot}


def clean_code(text: str):
    for fence in ["```typescript", "```ts", "```"]:
        text = text.replace(fence, "")
    return text.strip()


def generate_autopmated_tests(state: TestState):
    print("Generating Playwright test using AI...")
    prompt = f"""
You are a QE automation engineer.
Convert the manual test case below into a Playwright test in TypeScript.

Rules:
- Use Playwright Test: import {{ test, expect }} from '@playwright/test';
- Write one test() for the whole test case, using the `page` fixture.
- Start the test with `await page.goto('{state['app_url']}');`.
- Use await expect() for every verification step.
- Use locators like getByRole() and getByPlaceholder() based on the page snapshot below.
- Only use elements that exist in the page snapshot. Do not guess the page title.
- If an element named in the test case does not exist in the page snapshot,
  do not replace it. Use the exact name from the test case so the test fails.
- Return ONLY TypeScript code. No explanation, no markdown.

Manual test case:
{state['test_cases']}

Page snapshot of the starting page (real elements on the page):
{state['page_snapshot']}
"""
    response = llm.invoke(prompt)
    return {
        "test_code": clean_code(response.content),
        "automation_attempts": 1,
    }


def save_test_automated_tests(state: TestState):
    output_file = state["automated_output_file"]
    print(f"Saving test to {output_file}")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as file:
        file.write(state["test_code"])
    return {}


def run_test(state: TestState):
    print(f"Running the generated test (attempt {state['automation_attempts']})...")
    npx_command = "npx.cmd" if os.name == "nt" else "npx"
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    test_file = os.path.relpath(state["automated_output_file"], project_root).replace(os.sep, "/")
    result = subprocess.run(
        [
            npx_command,
            "playwright",
            "test",
            test_file,
            "--headed",
            "--reporter=list",
        ],
        cwd=project_root,
        capture_output=True,
        text=True,
    )
    passed = result.returncode == 0
    run_result = result.stdout + result.stderr
    print("Test PASSED" if passed else "Test FAILED")
    if not passed:
        print(f"Playwright output:\n{run_result}")

    test_results_dir = os.path.join(project_root, "test-results")
    for context_file in glob.glob(
        os.path.join(test_results_dir, "**", "error-context.md"),
        recursive=True,
    ):
        with open(context_file, encoding="utf-8") as file:
            run_result += "\n\nPage at the moment of failure:\n" + file.read()

    return {"run_result": run_result, "passed": passed}


def fix_test(state: TestState):
    print("Asking AI to fix the test using the error message...")
    prompt = f"""
The Playwright test below failed. Fix it.
The error message contains a snapshot of the real page at the moment it failed.
Use it, and the starting page snapshot below, to correct locators and expected values.
Only use elements that exist in a snapshot. Do not guess.
If an element named in the test case does not exist in a snapshot,
do not replace it. Keep the exact name from the test case so the test keeps failing.
Return ONLY the full fixed TypeScript code. No explanation, no markdown.

Manual test case:
{state['test_cases']}

Page snapshot of the starting page (real elements on the page):
{state['page_snapshot']}

Test code:
{state['test_code']}

Error message:
{state['run_result']}
"""
    response = llm.invoke(prompt)
    return {
        "test_code": clean_code(response.content),
        "automation_attempts": state["automation_attempts"] + 1,
    }


def route_test_result(state: TestState):
    if state["passed"] or state["automation_attempts"] >= 3:
        return "finished"
    return "fix"


builder = StateGraph(TestState)
builder.add_node("docuemnt_loader", docuemnt_loader)
builder.add_node("requirement_Analyzer", requirement_Analyzer)
builder.add_node("testcase_generator", testcase_generator)
builder.add_node("validate_testcases", validate_testcases)
builder.add_node("human_review", human_review)

builder.add_node("save_testcases", save_testcases)
builder.add_node("read_page", read_page)
builder.add_node("generate_autopmated_tests", generate_autopmated_tests)
builder.add_node("save_test_automated_tests", save_test_automated_tests)
builder.add_node("run_test", run_test)
builder.add_node("fix_test", fix_test)

builder.add_edge(START, "docuemnt_loader")
builder.add_edge("docuemnt_loader", "requirement_Analyzer")
builder.add_edge("requirement_Analyzer", "testcase_generator")
builder.add_edge("testcase_generator", "validate_testcases")

builder.add_conditional_edges(
    "human_review",
    route,
    {"approved": "save_testcases", "rejected": END, "edit": "testcase_generator"},
)

builder.add_edge("validate_testcases", "human_review")
builder.add_edge("save_testcases", "read_page")
builder.add_edge("read_page", "generate_autopmated_tests")
builder.add_edge("generate_autopmated_tests", "save_test_automated_tests")
builder.add_edge("save_test_automated_tests", "run_test")
builder.add_conditional_edges(
    "run_test",
    route_test_result,
    {"finished": END, "fix": "fix_test"},
)
builder.add_edge("fix_test", "save_test_automated_tests")


input_file = os.path.join(os.path.dirname(__file__), "testcases", "TC001.txt")
output_file = os.path.join(os.path.dirname(__file__), "output", "test_cases.json")
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
automated_output_file = os.path.join(
    project_root, "tests", "generated_automated", "test_login.spec.ts"
)
app_url = "https://opensource-demo.orangehrmlive.com/web/index.php/auth/login"

graph = builder.compile(checkpointer=MemorySaver())
config = {"configurable": {"thread_id": "qa-auto-001"}}
result = graph.invoke(
    {
        "input_file": input_file,
        "output_file": output_file,
        "automated_output_file": automated_output_file,
        "app_url": app_url,
    },
    config=config,
)

print(graph.get_graph().draw_ascii())

snap = graph.get_state(config)

while snap.next:
    decision = input("Enter approve, edit, or reject: ").strip().lower()
    while decision not in {"approve", "edit", "reject"}:
        decision = input("Please enter approve, edit, or reject: ").strip().lower()

    feedback = ""
    if decision == "edit":
        feedback = input("Enter feedback for the edit: ")

    result = graph.invoke(
        Command(resume={"decision": decision, "feedback": feedback}),
        config=config,
    )
    snap = graph.get_state(config)
