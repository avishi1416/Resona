# Hugging Face Docker Space for the Resona demo.
# Space layout:  Dockerfile (this file), demo/ (with demo/model/ files), resona/ (for Grad-CAM)
FROM python:3.11-slim
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY --chown=user requirements-demo.txt .
RUN pip install --no-cache-dir -r requirements-demo.txt \
 && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
# (remove the torch line above for a much smaller image; panel 04 is then hidden)
COPY --chown=user demo ./demo
COPY --chown=user resona ./resona
USER user
EXPOSE 7860
CMD ["uvicorn", "demo.server:app", "--host", "0.0.0.0", "--port", "7860"]
