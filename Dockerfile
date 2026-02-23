# 1. Use an official lightweight Python image
FROM python:3.9-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy the requirements file and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy all your project files into the container
# This includes your app.py, api.py, artifacts folder, and data folder
COPY . .

# 5. Expose the port Streamlit runs on
EXPOSE 8501

# 6. Command to run your Streamlit dashboard when the container starts
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]