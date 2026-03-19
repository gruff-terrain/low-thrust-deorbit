# This linux distro ships with conda
FROM continuumio/miniconda3:latest

# Set working directory
WORKDIR /app

# Set up conda environment
COPY environment.yml .
RUN conda env create -f environment.yml
RUN echo "conda activate run_env" >> ~/.bashrc
ENV PATH=/opt/conda/envs/run_env/bin:$PATH

# Set up program files
COPY . .
RUN find /app -type f -name "*.py" -exec chmod +x {} \;

# Default to bash
CMD ["/bin/bash"]