from engine.evaluation.execution_labels import (
    BLOCKED,
    CLOUD_EXECUTION,
    ESTIMATED,
    ESTIMATED_RESULT,
    FAILED,
    LOCAL_CPU_EXECUTION,
    MEASURED,
    MOCKED,
    MOCK_TEST,
    PREPARED_NOT_EXECUTED,
    resolve_execution_class,
    resolve_measurement_status,
    validate_execution_labels
)


EMPTY = "EMPTY"
MEASURED_LOCAL = "MEASURED_LOCAL"
MEASURED_CLOUD = "MEASURED_CLOUD"
MIXED_INVALID = "MIXED_INVALID"

_VALID_CLAIMS = {
    MEASURED_LOCAL,
    MEASURED_CLOUD,
    MOCK_TEST,
    ESTIMATED_RESULT
}

_INVALID_STATUSES = {
    FAILED,
    BLOCKED,
    PREPARED_NOT_EXECUTED
}

_NEGATIVE_RECORD_STATUSES = _INVALID_STATUSES | {
    "PREPARED",
    "FAILED_EXECUTION",
    "BLOCKED_BY_PREFLIGHT"
}

_ALLOWED_CLASSES = {
    MEASURED: {LOCAL_CPU_EXECUTION, CLOUD_EXECUTION},
    MOCKED: {MOCK_TEST},
    ESTIMATED: {ESTIMATED_RESULT}
}


class CohortError(ValueError):
    pass


def _coerce_records(records):
    if records is None:
        return []
    try:
        return list(records)
    except TypeError:
        return None


def _claim_class(execution_class, measurement_status):
    if measurement_status == MEASURED:
        if execution_class == LOCAL_CPU_EXECUTION:
            return MEASURED_LOCAL
        if execution_class == CLOUD_EXECUTION:
            return MEASURED_CLOUD
    if measurement_status == MOCKED and execution_class == MOCK_TEST:
        return MOCK_TEST
    if measurement_status == ESTIMATED and execution_class == ESTIMATED_RESULT:
        return ESTIMATED_RESULT
    return None


def _result(claim_class, reasons=None, execution_class=None,
            measurement_status=None):
    return {
        "claim_class": claim_class,
        "reasons": list(reasons or []),
        "execution_class": execution_class,
        "measurement_status": measurement_status
    }


def _analyze(records):
    record_list = _coerce_records(records)

    if record_list is None:
        return _result(MIXED_INVALID, ["Records must be iterable."])

    if not record_list:
        return _result(EMPTY)

    reasons = []
    classes = set()
    statuses = set()

    for index, record in enumerate(record_list):
        prefix = "Record " + str(index) + ": "

        for reason in validate_execution_labels(record):
            reasons.append(prefix + reason)

        execution_class = resolve_execution_class(record)
        measurement_status = resolve_measurement_status(record)

        if execution_class is None:
            reasons.append(prefix + "Execution class is invalid.")
        if measurement_status is None:
            reasons.append(prefix + "Measurement status is invalid.")

        if measurement_status in _INVALID_STATUSES:
            reasons.append(
                prefix + "Measurement status is not usable: "
                + str(measurement_status)
            )

        if isinstance(record, dict):
            if record.get("success") is False:
                reasons.append(prefix + "Record success is false.")

            record_status = record.get("status")
            if isinstance(record_status, str):
                normalized = record_status.strip().upper()
                if normalized in _NEGATIVE_RECORD_STATUSES:
                    reasons.append(
                        prefix + "Record status is not usable: "
                        + str(record_status)
                    )

        if execution_class is not None and measurement_status is not None:
            allowed = _ALLOWED_CLASSES.get(measurement_status)
            if allowed is None or execution_class not in allowed:
                reasons.append(
                    prefix + "Execution class does not match status."
                )
            elif measurement_status not in _INVALID_STATUSES:
                classes.add(execution_class)
                statuses.add(measurement_status)

    if len(classes) > 1:
        reasons.append("Cohort mixes execution classes.")
    if len(statuses) > 1:
        reasons.append("Cohort mixes measurement statuses.")

    if reasons:
        return _result(
            MIXED_INVALID,
            ["Cohort is mixed or invalid."] + reasons
        )

    execution_class = next(iter(classes))
    measurement_status = next(iter(statuses))
    claim_class = _claim_class(execution_class, measurement_status)
    if claim_class is None:
        return _result(MIXED_INVALID, ["Cohort claim class is invalid."])
    return _result(
        claim_class,
        [],
        execution_class,
        measurement_status
    )


def classify_cohort(records):
    return _analyze(records)["claim_class"]


def validate_cohort(records):
    analysis = _analyze(records)
    claim_class = analysis["claim_class"]
    valid = claim_class in _VALID_CLAIMS

    if valid:
        reasons = []
        execution_class = analysis["execution_class"]
        measurement_status = analysis["measurement_status"]
    else:
        reasons = analysis["reasons"] or ["Cohort is not valid."]
        execution_class = None
        measurement_status = None

    return {
        "valid": valid,
        "reasons": reasons,
        "execution_class": execution_class,
        "measurement_status": measurement_status,
        "claim_class": claim_class,
        "measured": valid and measurement_status == MEASURED
    }


def require_measurement(records, expected_status=MEASURED, execution_class=None):
    record_list = _coerce_records(records)
    validation = validate_cohort(record_list)

    if not validation["valid"]:
        raise CohortError("Cohort is invalid: " + "; ".join(
            validation["reasons"]
        ))

    if not validation["measured"]:
        raise CohortError("Cohort is not measured.")

    if validation["measurement_status"] != expected_status:
        raise CohortError("Cohort measurement status does not match.")

    if execution_class is not None and \
            validation["execution_class"] != execution_class:
        raise CohortError("Cohort execution class does not match.")

    return record_list if record_list is not None else []
