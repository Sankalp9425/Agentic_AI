FROM us-central1-docker.pkg.dev/turing-gpt/gdm-agentic-vet-ext/colab-bench:2.0.0

COPY notebook.ipynb /workspace/
COPY data/ /workspace/data/

RUN pip install --no-cache-dir \
    pandas==2.3.3 \
    numpy==2.2.0 \
    scipy==1.14.1

ENTRYPOINT ["/entrypoint.sh"]
