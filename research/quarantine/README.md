# Quarantine records

Every third-party model and runtime the voice uses was checked before it ran on the author's
machine: first in a virtual machine with its network traffic captured (`tools/quarantine/`, the
"VM half"), then, for what needs the real graphics card, in a sealed run on the host
(`tools/quarantine/sealed_run.sh`: loopback only, every packet and DNS lookup recorded, every file
written listed; its negative control is `tools/quarantine/sealed-control/`). Each folder here is
one model or runtime: what was downloaded and its hashes, what each check found, and the licenses
as read from the files.

The labels on findings say how each was established:

- [1] ran it and watched what happened;
- [2] read the actual file or binary;
- [3] read the project's own documentation or repository (with the address and date);
- [4] someone else said so, unconfirmed.
