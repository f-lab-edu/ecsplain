#!/bin/bash

apt-get update
apt-get install -y unzip

curl "https://awscli.amazonaws.com/awscli-exe-linux-aarch64-2.15.40.zip" -o "awscliv2.zip"
unzip awscliv2.zip
./aws/install --update

aws s3 cp s3://ecsplainer-crawl-bucket/default/retrieval_pool/20251209-043118/36f808d5eb334206b61ac60e3bbc7e68/chroma_doc/ storage/chroma_db --recursive

exec "$@"