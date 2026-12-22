---
description: Review currently staged git changes with the read-only reviewer agent.
agent: reviewer
---

Review the staged changes below. Focus area (optional): $ARGUMENTS

### Staged Diff Summary
!`git diff --cached --stat`

### Staged Diff
!`git diff --cached`

If the staged diff is empty, say so clearly and ask the user to stage changes first.
