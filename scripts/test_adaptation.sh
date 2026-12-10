#!/bin/bash

printf '%s\n' torch==2.2.1 torchvision==0.17.1 torchaudio==2.2.1 torchsurv==0.1.6 \
    torchmetrics==1.9.0 lightning-utilities==0.15.3 > /tmp/camel-pip-constraints.txt
python3 -m pip install --no-cache-dir --constraint /tmp/camel-pip-constraints.txt \
    torchsurv==0.1.6 torchmetrics==1.9.0 lightning-utilities==0.15.3

cd /camel_nki_uu_mount/CAMEL
PYTHONPATH=src:/camel_nki_uu_mount/MIL-Lab pytest -q src/camel/unit_tests/test_adaptation.py