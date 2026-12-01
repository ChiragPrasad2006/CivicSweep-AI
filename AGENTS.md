## Tool Execution Rules
- NEVER call native Antigravity (`agy`) tools such as `read_file`, `write_file`, or `run_command`. They are blocked by the environment.
- ALWAYS use the provided Hermes MCP/function tools (`<tool_call>`) for all file reads, edits, and terminal actions.
- If a file read is blocked or you already have the file contents in context, do not retry the read; proceed with the information you already have.

## Mandatory Skill Discovery
- Before executing any task, planning, or answering domain-specific requests, inspect the available skills list in your context.
- If ANY installed skill matches or partially relates to the user's request, you MUST call `skill_view(skill_name)` FIRST to load its full instructions before taking any other action.
- Never improvise a workflow when an installed skill exists for that domain.
- If no installed skill covers the user's request, use your skill management/search tools (or run hermes skills search <topic>) to check the Skills Hub and ask to install a matching skill before proceeding.