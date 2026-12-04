FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "-m", "scripts.ask", "--question", "What is the overall accuracy of GPT-4o on JudgeBench?"]
