#!/bin/bash
# Sulla mini VM regia: carica un file di neuman-t4 nel bucket usando il token dell'account regia-neuman
# (l'account della VM neuman-t4 puo' solo leggere i bucket), poi confronta l'MD5 locale con quello del bucket.
# Uso: carica_bucket.sh PERCORSO_SU_NEUMAN NOME_NEL_BUCKET. Esce con 0 solo se le somme coincidono.
IP=10.164.0.3; B=gs://project-bb123540-8764-40b7-81a-risultati-neuman
SSH="ssh -i $HOME/.ssh/regia -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o BatchMode=yes franz17@$IP"
gcloud auth print-access-token | $SSH "umask 077; cat > /tmp/token_regia" || exit 1
$SSH "CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False gcloud storage cp $1 $B/$2 --access-token-file=/tmp/token_regia -q" || { $SSH "rm -f /tmp/token_regia"; exit 1; }
LOCALE=$($SSH "python3 -c \"import hashlib, base64; h = hashlib.md5(); f = open('$1'.replace('~', '/home/franz17'), 'rb'); [h.update(b) for b in iter(lambda: f.read(1 << 22), b'')]; print(base64.b64encode(h.digest()).decode())\"")
$SSH "rm -f /tmp/token_regia"
REMOTO=$(gcloud storage objects describe $B/$2 --format="value(md5_hash)")
echo "MD5 su neuman-t4: $LOCALE  nel bucket: $REMOTO"
[ -n "$LOCALE" ] && [ "$LOCALE" = "$REMOTO" ]
