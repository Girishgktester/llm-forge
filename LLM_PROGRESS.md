# LLM Learning Progress Tracker

Use this checklist to track concepts you have studied and practiced in LLM Forge. Mark an item complete when you can explain the concept and run or adapt the linked example. All items start unchecked so progress reflects your own learning.

**Status:** `[ ]` Not completed · `[x]` Completed

## 1. LLM and LangChain fundamentals

Examples: [`Daily/langchain/Fundamentals/`](Daily/langchain/Fundamentals/) · [`Daily/langchain/Chat_and_Memory/`](Daily/langchain/Chat_and_Memory/)

- [ ] Explain the basic request/response flow between an application and a chat model.
- [ ] Configure a model and invoke it with a prompt.
- [ ] Build and reuse prompt templates with input variables.
- [ ] Explain message roles and how chat history affects a response.
- [ ] Use runnables to compose prompt, model, and output stages.
- [ ] Add conversation history and compare short-lived and persistent conversation state.
- [ ] Explain how model/provider configuration and credentials are supplied to an example.

## 2. Tools, agents, and integrations

Examples: [`Daily/langchain/Tools_and_Agents/`](Daily/langchain/Tools_and_Agents/) · [`Daily/langchain/Integrations/`](Daily/langchain/Integrations/)

- [ ] Define a tool with a clear description and typed inputs.
- [ ] Explain how an agent decides whether to call a tool and how tool results return to the model.
- [ ] Run an agent with multiple tools and inspect the tool-call arguments and results.
- [ ] Handle external tool/API configuration through environment variables.
- [ ] Connect an external integration and understand its authentication and permission boundaries.
- [ ] Compare a direct model call with an agent/tool workflow.

## 3. Retrieval-augmented generation (RAG)

Examples: [`Daily/langchain/RAG/`](Daily/langchain/RAG/) · [`dataset/`](dataset/)

- [ ] Explain the ingestion, chunking, embedding, retrieval, and generation stages.
- [ ] Load content from files and web sources and inspect the resulting documents.
- [ ] Create and query a vector store; explain what embeddings contribute.
- [ ] Compare semantic vector search with keyword retrieval such as BM25.
- [ ] Combine retrieval methods with hybrid/ensemble search.
- [ ] Apply metadata filtering and explain its effect on retrieved context.
- [ ] Compare MMR diversification and reranking approaches.
- [ ] Explain how content hashing and change detection support incremental indexing.
- [ ] Trace a retrieved passage from source ingestion into a generated answer.

## 4. LangGraph workflows

Examples: [`Daily/langgraph/`](Daily/langgraph/) · [`Daily/langgraph/README.md`](Daily/langgraph/README.md)

- [ ] Model a workflow as state, nodes, edges, and a terminal state.
- [ ] Build a sequential graph and inspect its execution path.
- [ ] Add conditional routing and describe the condition for each branch.
- [ ] Explain how state updates are returned by a node and consumed downstream.
- [ ] Add tools to a graph and understand how tool results enter state/messages.
- [ ] Use a checkpointer to resume a workflow with the same thread identifier.
- [ ] Pause execution with an interrupt and resume it with human input.
- [ ] Implement a human approval/edit/reject loop with bounded retries.
- [ ] Explain how tracing and Studio configuration help inspect graph runs.

## 5. Evaluation and QA automation

Examples: [`Daily/deepeval/`](Daily/deepeval/) · [`Daily/deepeval/test_case_generation_agent/`](Daily/deepeval/test_case_generation_agent/) · [`Daily/langgraph/`](Daily/langgraph/)

- [ ] Create a structured test case and validate its shape with Pydantic.
- [ ] Generate test cases from a requirement without adding unsupported behavior.
- [ ] Revise generated cases from reviewer feedback while preserving the workflow state.
- [ ] Explain the purpose and required inputs of answer relevancy and faithfulness metrics.
- [ ] Evaluate with multiple metrics and inspect scores, reasons, and failures safely.
- [ ] Distinguish ordinary model responses from traced agent/tool executions for trace metrics.
- [ ] Connect approved structured test cases to a later automation/code-generation step.
- [ ] Run a Playwright test and interpret its result, report, and failure evidence.

## 6. Providers, configuration, and tracing

Examples: [`core/`](core/) · [`.env.example`](.env.example) · [`README.md`](README.md)

- [ ] Explain the repository's online and local model modes and where each is configured.
- [ ] Select a model supported by the configured provider endpoint.
- [ ] Keep credentials in local environment configuration rather than source code.
- [ ] Identify which standalone examples use their own model/provider configuration.
- [ ] Enable LangSmith tracing and locate a run in the configured project.
- [ ] Diagnose a failed run by checking model identifier, endpoint, credentials, network, and trace/error details.

## Learning notes and next steps

- **Current focus:**
- **Last completed topic:**
- **Concepts to revisit:**
- **Next example to run:**
- **Questions or observations:**
