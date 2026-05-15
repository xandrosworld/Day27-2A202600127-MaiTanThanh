# Day27 Track 3 - HITL PR Review Submission

Student: Mai Tan Thanh

Student ID: 2A202600127

Screenshots:

- `screenshots/2A202600127_MaiTanThanh_PR1_human_approval.png`
  - PR: https://github.com/VinUni-AI20k/PR-Demo/pull/1
  - Flow: human approval -> approve -> posted comment

- `screenshots/2A202600127_MaiTanThanh_PR2_escalation.jpg`
  - PR: https://github.com/VinUni-AI20k/PR-Demo/pull/2
  - Flow: escalation -> reviewer answers -> synthesized review -> posted comment

Useful audit replay commands:

```bash
uv run python -m audit.replay --thread c6f3dd49-8d25-4907-b29a-d86397b96524
uv run python -m audit.replay --thread fc1fc28c-ada3-4d6a-8e3e-039a0ce94903
```
