#!/bin/bash
# Test script for Colab Bench task
# This script:
# 1. Runs pytest tests
# 2. Dumps rubric contents for host-side LLM evaluation (if rubric.yaml exists)

# Track failures but don't exit immediately on errors
# We handle exit codes explicitly
EXIT_CODE=0

# Paths
SCRIPTS_DIR="/scripts"
VERIFIER_DIR="/logs/verifier"

# Check working directory
if [ "$PWD" = "/" ]; then
    echo "Error: No working directory set. Please set a WORKDIR in your Dockerfile."
    exit 1
fi

# Bridge: agent writes /workspace/variables.json; tests still read
# /logs/verifier/notebook_variables.json (the colab-bench convention).
if [ -f /workspace/variables.json ]; then
    cp /workspace/variables.json "$VERIFIER_DIR/notebook_variables.json"
fi

echo "=================================================="
echo "STEP 1: Running unit tests"
echo "=================================================="

pip install numpy 2>/dev/null || true
pytest --ctrf $VERIFIER_DIR/ctrf.json /tests/test_output.py -rA -v
PYTEST_EXIT=$?
if [ $PYTEST_EXIT -eq 5 ]; then
    echo "⚠ No unit tests found"
elif [ $PYTEST_EXIT -ne 0 ]; then
    echo "⚠ Pytest failed with exit code $PYTEST_EXIT"
    EXIT_CODE=1
fi

# Step 2: Dump rubric contents (optional, for host-side LLM evaluation)
if [ -f "/tests/rubric.yaml" ]; then
    echo ""
    echo "=================================================="
    echo "STEP 2: Dumping rubric contents"
    echo "=================================================="

    if [ -f "$SCRIPTS_DIR/dump_rubric.py" ]; then
        python $SCRIPTS_DIR/dump_rubric.py || {
            echo "⚠ Rubric content dump failed with exit code $?"
            # Don't fail the test - rubric evaluation will happen on host side
        }
    else
        echo "Warning: dump_rubric.py not found, skipping rubric content dump"
    fi
else
    echo ""
    echo "No rubric.yaml found, skipping rubric content dump"
fi

echo ""
echo "=================================================="
echo "All tests completed!"
echo "=================================================="

if [ $EXIT_CODE -ne 0 ]; then
    echo "⚠ Some tests failed (exit code: $EXIT_CODE)"
    echo 0 > $VERIFIER_DIR/reward.txt
else
    echo "✓ All tests passed!"
    echo 1 > $VERIFIER_DIR/reward.txt
fi
