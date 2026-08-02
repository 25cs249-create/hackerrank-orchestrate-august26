# Message Notification Router Architecture

## Overview

This project implements a deterministic message notification routing pipeline for the HackerRank Orchestrate challenge.

The solution processes incoming messages, enriches them with contextual information, classifies each message, determines the appropriate notification action, and generates an output CSV matching the required submission contract.

The implementation is entirely deterministic and does not rely on machine learning models, external APIs, or network access.

---

# Architecture

The pipeline is organized into five logical modules.

## Module 0 – Startup & Contract Validation

- Resolve repository paths
- Load challenge contracts
- Validate required files
- Emit startup diagnostics

---

## Module 1 – Data Ingestion & Indexing

Builds lookup indexes from the provided CSV datasets.

Examples include:

- Users
- Businesses
- Groups
- Media
- Message history
- Business history
- Daily summaries

---

## Module 2 – Feature Assembly

Constructs enriched feature objects for every input message.

This layer combines:

- Timestamp context
- Entity context
- Historical evidence
- Media features

without modifying the original input records.

---

## Module 3 – Hierarchical Classification

Performs deterministic message classification using repository-derived signals.

Produces categories such as:

- personal
- urgent
- payment
- promotion
- business_update
- greeting
- forward
- spam
- scam
- event
- unknown

The classifier is rule-based and reproducible.

---

## Module 4 – Decision Engine

Transforms the classification result into a notification decision.

Produces:

- action
- confidence
- reason
- evidence_message_ids

using deterministic precedence rules.

---

## Module 5 – Output Writer

Generates the required submission CSV.

The writer:

- preserves input ordering
- preserves evidence ordering
- writes the exact required columns
- validates row counts before completion

---

# Design Principles

- Deterministic execution
- No machine learning
- No external services
- Read-only feature processing
- Modular architecture
- Stable output generation
- Reproducible results

---

# Repository Structure

```
code/
│
├── main.py
├── classification_engine.py
├── decision_engine.py
├── output_writer.py
├── patterns.py
└── ...
```

---

# Execution

Run:

```bash
python code/main.py
```

The pipeline generates:

```
dataset/output.csv
```

---

# Output

The generated CSV conforms to the required challenge contract and contains one output row for every input message.

Generated fields include:

- message_id
- action
- message_type
- confidence
- reason
- evidence_message_ids

---

# Validation

The solution was validated by:

- successful compilation
- deterministic execution
- repository contract checks
- output schema validation
- row count verification
- ordering verification
- whitespace checks

---

# Technologies

- Python 3
- Standard Library only

No third-party dependencies are required.

---

# Notes

The implementation is intentionally modular to separate:

- data ingestion
- feature construction
- message classification
- decision making
- output generation

This separation keeps the pipeline deterministic, maintainable, and easy to validate.