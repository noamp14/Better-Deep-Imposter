import json
from collections import defaultdict

with open("enterprise-attack.json", encoding="utf-8") as f:
    bundle = json.load(f)

objects = bundle["objects"]

# Index by ID
by_id = {o["id"]: o for o in objects}

# Extract tactics (x-mitre-tactic)
tactics = [o for o in objects if o["type"] == "x-mitre-tactic"]
tactic_order = {t["x_mitre_shortname"]: t["name"] for t in tactics}

# Extract techniques and sub-techniques
techniques = [o for o in objects if o["type"] == "attack-pattern" and not o.get("revoked", False) and not o.get("x_mitre_deprecated", False)]

# Map tactic shortname -> list of (technique, [sub-techniques])
tactic_techniques = defaultdict(list)
sub_by_parent = defaultdict(list)

for t in techniques:
    tid = t.get("external_references", [{}])[0].get("external_id", "")
    if "." in tid:
        # sub-technique — find parent
        parent_id = tid.rsplit(".", 1)[0]
        sub_by_parent[parent_id].append(t)
    else:
        for phase in t.get("kill_chain_phases", []):
            if phase["kill_chain_name"] == "mitre-attack":
                tactic_techniques[phase["phase_name"]].append(t)

# Sort techniques and sub-techniques by ID
for tac in tactic_techniques:
    tactic_techniques[tac].sort(key=lambda x: x["external_references"][0]["external_id"])
for parent in sub_by_parent:
    sub_by_parent[parent].sort(key=lambda x: x["external_references"][0]["external_id"])

# Tactic display order (as in ATT&CK)
tactic_display_order = [
    "reconnaissance", "resource-development", "initial-access", "execution",
    "persistence", "privilege-escalation", "defense-evasion", "credential-access",
    "discovery", "lateral-movement", "collection", "command-and-control",
    "exfiltration", "impact"
]

lines = []
for shortname in tactic_display_order:
    tac_name = tactic_order.get(shortname, shortname.replace("-", " ").title())
    lines.append(f"\n{'='*60}")
    lines.append(f"{tac_name.upper()}")
    lines.append(f"{'='*60}")
    for tech in tactic_techniques.get(shortname, []):
        tid = tech["external_references"][0]["external_id"]
        name = tech["name"]
        lines.append(f"  {tid}  {name}")
        for sub in sub_by_parent.get(tid, []):
            sid = sub["external_references"][0]["external_id"]
            sname = sub["name"]
            lines.append(f"      {sid}  {sname}")

output = "\n".join(lines)
with open("attack_map.txt", "w", encoding="utf-8") as f:
    f.write(output)

print(f"Done — {len(lines)} lines written to attack_map.txt")
