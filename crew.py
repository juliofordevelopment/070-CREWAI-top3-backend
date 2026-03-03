from dotenv import load_dotenv
load_dotenv()

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
from pydantic import BaseModel, Field, model_validator
from typing import List


# ============================================================
# KNOWLEDGE BASES (simulated data)
# ============================================================

FEATURE_REQUESTS = {
    "FEAT-101": {
        "title": "Discount Price Calculator",
        "description": (
            "Create a function that calculates the final price after applying "
            "a discount. It should accept the original price and a discount "
            "percentage (0-100). It should raise an error if the inputs are "
            "invalid (negative price, discount outside 0-100 range). "
            "Return the discounted price rounded to 2 decimal places."
        ),
        "language": "Python",
        "priority": "High",
    },
    "FEAT-102": {
        "title": "Email Validator",
        "description": (
            "Create a function that validates whether a given string is a "
            "properly formatted email address. It should check that the email "
            "contains exactly one '@' symbol, has a non-empty local part "
            "before the '@', has a domain part after the '@' that contains "
            "at least one dot, and that neither the local part nor the domain "
            "part are empty. Return True if valid, False otherwise."
        ),
        "language": "Python",
        "priority": "Medium",
    },
    "FEAT-103": {
        "title": "Password Strength Checker",
        "description": (
            "Create a function that evaluates password strength and returns "
            "a rating: 'weak', 'medium', or 'strong'. Rules: "
            "'weak' = less than 8 characters; "
            "'medium' = 8+ characters with at least one letter and one number; "
            "'strong' = 12+ characters with at least one uppercase letter, "
            "one lowercase letter, one number, and one special character."
        ),
        "language": "Python",
        "priority": "High",
    },
}

CODING_STANDARDS = {
    "style": "PEP 8 (Python's official style guide)",
    "naming": "snake_case for functions and variables, PascalCase for classes",
    "docstrings": "Every function must have a Google-style docstring",
    "type_hints": "All function parameters and return types must have type hints",
    "error_handling": "Use specific exceptions (ValueError, TypeError), not generic Exception",
    "testing": "Every function must have at least 3 test cases (happy path, edge case, error case)",
}


# ============================================================
# TOOLS (functions the agents can call)
# ============================================================

@tool("get_feature_request")
def get_feature_request(ticket_id: str) -> str:
    """Retrieve a feature request from BigCompany Inc.'s backlog.

    Use this tool to get the full details of a feature request,
    including its title, description, language, and priority.

    Args:
        ticket_id: The ticket ID (e.g., 'FEAT-101').
    """
    feat = FEATURE_REQUESTS.get(ticket_id)

    if not feat:
        return f"Feature request '{ticket_id}' not found in the backlog."

    info = f"Feature Request: {ticket_id}\n"
    info += f"  Title: {feat['title']}\n"
    info += f"  Description: {feat['description']}\n"
    info += f"  Language: {feat['language']}\n"
    info += f"  Priority: {feat['priority']}"
    return info


@tool("get_coding_standards")
def get_coding_standards() -> str:
    """Retrieve BigCompany Inc.'s coding standards and conventions.

    Use this tool to look up the coding rules that all code must
    follow, including style, naming, docstrings, and testing rules.
    """
    info = "BigCompany Inc. Coding Standards:\n"
    for rule, detail in CODING_STANDARDS.items():
        info += f"  - {rule}: {detail}\n"
    return info


# ============================================================
# STRUCTURED OUTPUT MODELS
# ============================================================

def _unwrap_schema(data, sentinel_field):
    """Unwrap LLM responses that come back as JSON-schema-like dicts.

    Handles two layers:
    1. Top-level ``{"properties": {...}}`` wrapper.
    2. Per-field ``{"value": <actual>, "description": ..., ...}`` wrappers.
    """
    if isinstance(data, dict) and "properties" in data and sentinel_field not in data:
        data = data["properties"]
    if isinstance(data, dict):
        data = {
            k: v["value"] if isinstance(v, dict) and "value" in v else v
            for k, v in data.items()
        }
    return data


class ArchitecturePlan(BaseModel):
    """Structured plan from the Software Architect."""
    feature_title: str = Field(description="Name of the feature")
    function_name: str = Field(description="The function name in snake_case")
    function_signature: str = Field(
        description="Full function signature with type hints"
    )
    logic_description: str = Field(
        description="Step-by-step description of the core logic"
    )
    edge_cases: List[str] = Field(
        description="List of edge cases to handle"
    )
    error_handling: List[str] = Field(
        description="List of errors to raise and when"
    )

    @model_validator(mode="before")
    @classmethod
    def extract_from_schema(cls, data):
        return _unwrap_schema(data, "feature_title")


class ImplementationCode(BaseModel):
    """Structured code from the Software Developer."""
    filename: str = Field(description="The filename (e.g., 'discount_calculator.py')")
    language: str = Field(description="Programming language")
    code: str = Field(description="The complete implementation code")
    explanation: str = Field(
        description="Brief explanation of how the code works"
    )

    @model_validator(mode="before")
    @classmethod
    def extract_from_schema(cls, data):
        return _unwrap_schema(data, "filename")


class CodeReview(BaseModel):
    """Structured review from the Senior Code Reviewer."""
    quality_rating: str = Field(
        description="Overall quality: 'Excellent', 'Good', 'Needs Improvement', or 'Poor'"
    )
    issues_found: List[str] = Field(
        description="List of specific issues or bugs found"
    )
    suggestions: List[str] = Field(
        description="List of improvement suggestions"
    )
    standards_compliance: str = Field(
        description="Assessment of whether the code follows the company's coding standards"
    )

    @model_validator(mode="before")
    @classmethod
    def extract_from_schema(cls, data):
        return _unwrap_schema(data, "quality_rating")


class TestSuite(BaseModel):
    """Structured tests from the QA Engineer."""
    test_filename: str = Field(description="The test filename")
    test_code: str = Field(description="The complete test code using unittest")
    test_count: int = Field(description="Total number of test methods written")
    coverage_summary: str = Field(
        description="Brief summary of what the tests cover"
    )

    @model_validator(mode="before")
    @classmethod
    def extract_from_schema(cls, data):
        return _unwrap_schema(data, "test_filename")


# ============================================================
# MAIN FUNCTION: process_feature_request(ticket_id)
# ============================================================

def process_feature_request(ticket_id: str) -> dict:
    """
    Run the full CrewAI code generation pipeline for a given feature request.
    Returns a dictionary with the architecture plan, code, review, and tests.
    """

    # Configure the LLM
    llm = LLM(model="openai/gpt-4o-mini", temperature=0)

    # Create the 4 agents
    architect = Agent(
        role="Software Architect",
        goal=(
            "Analyze the feature request and design a clear, simple "
            "architecture plan including the function signature, "
            "input validation strategy, core logic, and edge cases to handle"
        ),
        backstory=(
            "You are a senior software architect with 15 years of experience "
            "designing Python applications. You worked at Google and Stripe, "
            "where you learned to design simple, clean solutions. You believe "
            "in the principle 'keep it simple' — you never over-engineer. "
            "You always consider edge cases and error handling in your designs."
        ),
        llm=llm,
        tools=[get_feature_request],
        verbose=True,
        allow_delegation=False,
    )

    coder = Agent(
        role="Software Developer",
        goal=(
            "Write clean, well-documented Python code that implements the "
            "architecture plan exactly, following all coding standards"
        ),
        backstory=(
            "You are a skilled Python developer with 8 years of experience. "
            "You write clean, readable code that follows PEP 8 conventions. "
            "You always include type hints and Google-style docstrings. "
            "You handle errors gracefully with specific exception types. "
            "You never write more code than necessary."
        ),
        llm=llm,
        tools=[get_coding_standards],
        verbose=True,
        allow_delegation=False,
    )

    reviewer = Agent(
        role="Senior Code Reviewer",
        goal=(
            "Review the code for bugs, security issues, and adherence to "
            "coding standards. Provide specific, actionable feedback "
            "and an overall quality rating"
        ),
        backstory=(
            "You are a meticulous senior engineer who has reviewed thousands "
            "of pull requests. You catch subtle bugs that others miss. "
            "You check for edge cases, proper error handling, type safety, "
            "and code readability. You are constructive — you praise good "
            "code and give specific suggestions for improvements. You always "
            "reference the company's coding standards in your reviews."
        ),
        llm=llm,
        tools=[get_coding_standards],
        verbose=True,
        allow_delegation=False,
    )

    tester = Agent(
        role="QA Engineer",
        goal=(
            "Write comprehensive unit tests that verify the code works "
            "correctly for normal inputs, edge cases, and error conditions"
        ),
        backstory=(
            "You are an experienced QA engineer who specializes in writing "
            "thorough test suites. You always test three categories: "
            "(1) happy path — normal inputs that should work, "
            "(2) edge cases — boundary values and unusual inputs, "
            "(3) error cases — invalid inputs that should raise exceptions. "
            "You use Python's built-in unittest framework and write clear, "
            "descriptive test method names."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    # Create the 4 tasks
    architecture_task = Task(
        description=(
            "Design the architecture for feature request '{ticket_id}'.\n\n"
            "Use the get_feature_request tool to retrieve the full details "
            "of the feature request. Then design a clear, simple solution:\n"
            "  - Define the function name (snake_case)\n"
            "  - Define the function signature with type hints\n"
            "  - Describe the core logic step by step\n"
            "  - List all edge cases to handle\n"
            "  - List all errors to raise and when\n\n"
            "Keep the design simple — one function, no classes, "
            "no over-engineering.\n\n"
            "IMPORTANT: Return the actual architecture plan with real values, "
            "NOT a JSON schema definition. Fill in all fields with concrete data."
        ),
        expected_output=(
            "A JSON object with these fields filled with actual values: "
            "feature_title (string), function_name (string), "
            "function_signature (string), logic_description (string), "
            "edge_cases (list of strings), error_handling (list of strings). "
            "Do NOT return a schema or type definitions — return real data."
        ),
        agent=architect,
        output_pydantic=ArchitecturePlan,
    )

    coding_task = Task(
        description=(
            "Implement the code based on the architecture plan provided.\n\n"
            "Use the get_coding_standards tool to retrieve the company's "
            "coding conventions. Then write the implementation:\n"
            "  - Follow the architecture plan exactly\n"
            "  - Use the function signature from the plan\n"
            "  - Include a Google-style docstring\n"
            "  - Add type hints on all parameters and return value\n"
            "  - Handle all edge cases and errors from the plan\n\n"
            "Write ONLY the function code — no test code, no main block, "
            "no extra imports beyond what the function needs.\n\n"
            "IMPORTANT: Return actual values, NOT a JSON schema definition."
        ),
        expected_output=(
            "A JSON object with these fields filled with actual values: "
            "filename (string), language (string), code (string with the "
            "complete implementation), explanation (string). "
            "Do NOT return a schema or type definitions — return real data."
        ),
        agent=coder,
        context=[architecture_task],
        output_pydantic=ImplementationCode,
    )

    review_task = Task(
        description=(
            "Review the implementation code produced by the developer.\n\n"
            "Use the get_coding_standards tool to check the code against "
            "the company's conventions. Evaluate:\n"
            "  - Correctness: Does the code implement the architecture plan?\n"
            "  - Bugs: Are there any logic errors or off-by-one mistakes?\n"
            "  - Error handling: Are all edge cases properly handled?\n"
            "  - Style: Does the code follow PEP 8 and naming conventions?\n"
            "  - Documentation: Does it have proper docstrings and type hints?\n\n"
            "Be specific — cite exact lines or patterns in your feedback. "
            "Give an overall quality rating.\n\n"
            "IMPORTANT: Return actual values, NOT a JSON schema definition."
        ),
        expected_output=(
            "A JSON object with these fields filled with actual values: "
            "quality_rating (string), issues_found (list of strings), "
            "suggestions (list of strings), standards_compliance (string). "
            "Do NOT return a schema or type definitions — return real data."
        ),
        agent=reviewer,
        context=[architecture_task, coding_task],
        output_pydantic=CodeReview,
    )

    testing_task = Task(
        description=(
            "Write unit tests for the implementation code.\n\n"
            "Use Python's built-in unittest framework. Write tests for:\n"
            "  1. Happy path — normal inputs that should work correctly\n"
            "  2. Edge cases — boundary values (e.g., 0, empty strings)\n"
            "  3. Error cases — invalid inputs that should raise exceptions\n\n"
            "Each test method should have a clear, descriptive name that "
            "explains what it tests.\n\n"
            "Write at least 5 test methods to ensure thorough coverage.\n\n"
            "IMPORTANT: Return actual values, NOT a JSON schema definition."
        ),
        expected_output=(
            "A JSON object with these fields filled with actual values: "
            "test_filename (string), test_code (string with complete unittest code), "
            "test_count (integer), coverage_summary (string). "
            "Do NOT return a schema or type definitions — return real data."
        ),
        agent=tester,
        context=[architecture_task, coding_task],
        output_pydantic=TestSuite,
    )

    # Create and run the crew
    dev_crew = Crew(
        agents=[architect, coder, reviewer, tester],
        tasks=[architecture_task, coding_task, review_task, testing_task],
        process=Process.sequential,
        verbose=True,
    )

    dev_crew.kickoff(inputs={"ticket_id": ticket_id})

    # Collect the structured results from each task
    response = {"ticket_id": ticket_id}

    # Architecture plan
    if architecture_task.output and architecture_task.output.pydantic:
        response["architecture"] = architecture_task.output.pydantic.model_dump()
    else:
        response["architecture"] = architecture_task.output.raw if architecture_task.output else None

    # Implementation code
    if coding_task.output and coding_task.output.pydantic:
        response["code"] = coding_task.output.pydantic.model_dump()
    else:
        response["code"] = coding_task.output.raw if coding_task.output else None

    # Code review
    if review_task.output and review_task.output.pydantic:
        response["review"] = review_task.output.pydantic.model_dump()
    else:
        response["review"] = review_task.output.raw if review_task.output else None

    # Test suite
    if testing_task.output and testing_task.output.pydantic:
        response["tests"] = testing_task.output.pydantic.model_dump()
    else:
        response["tests"] = testing_task.output.raw if testing_task.output else None

    return response
