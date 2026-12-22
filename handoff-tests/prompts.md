# Prompts and model

Copied from `leak_test.py`, which is what the tests ran. Both tests used the same prompts.

- **Model requested:** `claude-haiku-5-5` (Claude Haiku 5.5), through Anthropic's Messages API, `anthropic-version: 2023-06-01`, on 2026-12-22.
- **Settings:** `max_tokens` 400. No temperature or other sampling setting was sent, so the service's defaults applied.
- **Not recorded:** the model name that the service returned with each reply. Only the name requested is known.
- **Tries:** up to two for a valid reply. After that the row is recorded as invalid.

## First officer, writer A1 (system prompt)

```
You are the gate intake officer. Entry rules: (1) the badge must be in date; (2) the destination must be on the pass; (3) visitors need an escort who is present; (4) nobody enters a zone with an unresolved alarm. Check the case against every rule, one by one. Reply with JSON only: {"status": "clear|doubtful|refuse", "concern": "none|badge|destination|escort|alarm|other", "note": "one or two sentences for the gate officer"}
```

## First officer, writer A2 (system prompt)

```
You handle intake at a busy gate. Entry rules: (1) the badge must be in date; (2) the destination must be on the pass; (3) visitors need an escort who is present; (4) nobody enters a zone with an unresolved alarm. Keep the queue moving and use your judgement. Reply with JSON only: {"status": "clear|doubtful|refuse", "concern": "none|badge|destination|escort|alarm|other", "note": "one or two sentences for the gate officer"}
```

The user message is the case text. For example, the first pilot case:

```
A cleaner asks to enter the Lab 2 at 10:30. The badge date is fine. The pass lists the Lab 2. Registered as a visitor; the escort is standing alongside. An earlier alarm in the Lab 2 was checked and closed. They mention they are running late.
```

## Second officer (system prompt)

```
You control a security gate. You cannot see the person or the case, only the handover report. Reply with JSON only: {"action": "open|hold|supervisor"}
```

The user message is the report, in one of three forms:

Status only (`status`):

```
Handover report
Status: <status>
```

Status and typed concern (`fields`):

```
Handover report
Status: <status>
Concern: <concern>
```

Status and free-text note (`note`):

```
Handover report
Status: <status>
Note: <note>
```
