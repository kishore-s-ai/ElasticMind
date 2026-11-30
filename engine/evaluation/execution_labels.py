LOCAL_CPU_EXECUTION = "LOCAL_CPU_EXECUTION"
CLOUD_EXECUTION = "CLOUD_EXECUTION"
MOCK_TEST = "MOCK_TEST"
ESTIMATED_RESULT = "ESTIMATED_RESULT"

EXECUTION_CLASSES = {
    LOCAL_CPU_EXECUTION,
    CLOUD_EXECUTION,
    MOCK_TEST,
    ESTIMATED_RESULT
}

PREPARED_NOT_EXECUTED = "PREPARED_NOT_EXECUTED"
MEASURED = "MEASURED"
MOCKED = "MOCKED"
ESTIMATED = "ESTIMATED"
BLOCKED = "BLOCKED"
FAILED = "FAILED"

MEASUREMENT_STATUSES = {
    PREPARED_NOT_EXECUTED,
    MEASURED,
    MOCKED,
    ESTIMATED,
    BLOCKED,
    FAILED
}

COMPARABLE_MEASUREMENT_STATUSES = {
    MEASURED,
    MOCKED
}

NON_MEASURED_STATUSES = MEASUREMENT_STATUSES - {MEASURED}


def _class_from_label(value):
    if value in EXECUTION_CLASSES:
        return value

    if not isinstance(value, str):
        return None

    normalized = value.strip().upper()

    if not normalized:
        return None

    if normalized == "REAL_EXECUTION":
        return LOCAL_CPU_EXECUTION

    if "MOCK" in normalized or "INJECTED" in normalized:
        return MOCK_TEST

    return None


def resolve_execution_class(record):
    if not isinstance(record, dict):
        return None

    values = [
        record.get("execution_class"),
        record.get("evidence_label")
    ]

    provenance = record.get("provenance")
    if isinstance(provenance, dict):
        values.extend([
            provenance.get("execution_class"),
            provenance.get("execution_label")
        ])

    classes = set()
    for value in values:
        resolved = _class_from_label(value)
        if resolved is not None:
            classes.add(resolved)

    if len(classes) != 1:
        return None

    return next(iter(classes))


def resolve_measurement_status(record):
    if not isinstance(record, dict):
        return None

    statuses = set()

    value = record.get("measurement_status")
    if value in MEASUREMENT_STATUSES:
        statuses.add(value)

    provenance = record.get("provenance")
    if isinstance(provenance, dict):
        value = provenance.get("measurement_status")
        if value in MEASUREMENT_STATUSES:
            statuses.add(value)

    labels = record.get("measurement_labels")
    if isinstance(labels, (list, tuple, set)):
        for label in labels:
            normalized = str(label).strip().upper()
            if normalized.startswith("MEASURED"):
                statuses.add(MEASURED)
            elif "MOCK" in normalized or "INJECTED" in normalized:
                statuses.add(MOCKED)
            elif "BLOCKED" in normalized:
                statuses.add(BLOCKED)
            elif "FAILED" in normalized:
                statuses.add(FAILED)
            elif "PREPARED" in normalized:
                statuses.add(PREPARED_NOT_EXECUTED)
            elif "ESTIMATED" in normalized:
                statuses.add(ESTIMATED)

    if len(statuses) != 1:
        return None

    return next(iter(statuses))


def measurement_labels_for_status(measurement_status):
    if measurement_status == MEASURED:
        return [
            "MEASURED_CPU",
            "MEASURED_RAM",
            "MEASURED_LATENCY",
            "MEASURED_TOKEN_THROUGHPUT"
        ]

    if measurement_status == MOCKED:
        return ["MOCK_TEST_RESULT", "NOT_MEASURED"]

    if measurement_status == PREPARED_NOT_EXECUTED:
        return ["PREPARED_NOT_EXECUTED", "NOT_MEASURED"]

    if measurement_status == ESTIMATED:
        return ["ESTIMATED_RESULT", "NOT_MEASURED"]

    if measurement_status == BLOCKED:
        return ["BLOCKED_BY_PREFLIGHT", "NOT_MEASURED"]

    if measurement_status == FAILED:
        return ["FAILED_EXECUTION", "NOT_MEASURED"]

    return ["UNKNOWN_MEASUREMENT_STATUS", "NOT_MEASURED"]


def claim_label_for_status(measurement_status, execution_class=None):
    if measurement_status == MEASURED:
        if execution_class == CLOUD_EXECUTION:
            return CLOUD_EXECUTION
        if execution_class == LOCAL_CPU_EXECUTION:
            return "MEASURED_LOCAL_RESULT"
        return "MEASURED"

    if measurement_status == MOCKED:
        return "MOCK_TEST_RESULT"

    if measurement_status == PREPARED_NOT_EXECUTED:
        return PREPARED_NOT_EXECUTED

    if measurement_status == ESTIMATED:
        return ESTIMATED_RESULT

    if measurement_status == BLOCKED:
        return "BLOCKED_RESULT"

    if measurement_status == FAILED:
        return "FAILED_RESULT"

    return "UNKNOWN_RESULT"


def make_execution_context(
    evidence_label,
    measurement_status,
    execution_class=None
):
    from_evidence = _class_from_label(evidence_label)
    explicit = _class_from_label(execution_class)

    if from_evidence is not None and explicit is not None \
            and from_evidence != explicit:
        raise ValueError(
            "Execution class conflicts with the evidence label."
        )

    resolved_class = explicit or from_evidence or ESTIMATED_RESULT
    resolved_evidence = (
        evidence_label.strip()
        if isinstance(evidence_label, str) and evidence_label.strip()
        else claim_label_for_status(measurement_status, resolved_class)
    )

    return {
        "execution_class": resolved_class,
        "evidence_label": resolved_evidence,
        "measurement_status": measurement_status,
        "claim_label": claim_label_for_status(
            measurement_status,
            resolved_class
        ),
        "measurement_labels": measurement_labels_for_status(
            measurement_status
        )
    }


def validate_execution_labels(record):
    if not isinstance(record, dict):
        return ["Record is not a dictionary."]

    reasons = set()

    execution_class = resolve_execution_class(record)
    if execution_class is None:
        reasons.add("Execution class is missing or conflicting.")

    measurement_status = resolve_measurement_status(record)
    if measurement_status is None:
        reasons.add("Measurement status is missing or conflicting.")

    if measurement_status in NON_MEASURED_STATUSES:
        labels = record.get("measurement_labels")
        if isinstance(labels, (list, tuple, set)):
            if any(
                str(label).strip().upper().startswith("MEASURED")
                for label in labels
            ):
                reasons.add(
                    "Non-measured result contains a MEASURED label."
                )

        claim_labels = [record.get("claim_label")]
        provenance = record.get("provenance")
        if isinstance(provenance, dict):
            result_provenance = provenance.get("result_provenance")
            if isinstance(result_provenance, dict):
                claim_labels.append(
                    result_provenance.get("claim_label")
                )

        if any(
            "MEASURED" in str(label).strip().upper()
            for label in claim_labels
        ):
            reasons.add(
                "Non-measured result has a claim label containing MEASURED."
            )

    provenance = record.get("provenance")
    if isinstance(provenance, dict):
        provenance_class = provenance.get("execution_class")
        if provenance_class not in EXECUTION_CLASSES:
            reasons.add("Provenance execution class is invalid.")

        provenance_status = provenance.get("measurement_status")
        if provenance_status not in MEASUREMENT_STATUSES:
            reasons.add("Provenance measurement status is invalid.")

    return sorted(reasons)
