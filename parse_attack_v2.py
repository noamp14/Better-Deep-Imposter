import json
from collections import defaultdict

with open("enterprise-attack.json", encoding="utf-8") as f:
    bundle = json.load(f)

objects = bundle["objects"]

# Build lookup: external_id -> object
by_ext_id = {}
for o in objects:
    for ref in o.get("external_references", []):
        if ref.get("source_name") == "mitre-attack" and "external_id" in ref:
            by_ext_id[ref["external_id"]] = o

# Tactic order and display names from live website
TACTICS = [
    ("reconnaissance",          "Reconnaissance",          12),
    ("resource-development",    "Resource Development",     9),
    ("initial-access",          "Initial Access",          11),
    ("execution",               "Execution",               20),
    ("persistence",             "Persistence",             22),
    ("privilege-escalation",    "Privilege Escalation",    13),
    ("defense-evasion",         "Stealth",                 30),
    ("defense-impairment",      "Defense Impairment",      18),
    ("credential-access",       "Credential Access",       17),
    ("discovery",               "Discovery",               34),
    ("lateral-movement",        "Lateral Movement",         9),
    ("collection",              "Collection",              17),
    ("command-and-control",     "Command and Control",     18),
    ("exfiltration",            "Exfiltration",             9),
    ("impact",                  "Impact",                  15),
]

# Bucket techniques by tactic
tac_techs = defaultdict(list)
sub_by_parent = defaultdict(list)

techniques = [
    o for o in objects
    if o["type"] == "attack-pattern"
    and not o.get("revoked", False)
    and not o.get("x_mitre_deprecated", False)
]

for t in techniques:
    refs = t.get("external_references", [])
    tid = next((r["external_id"] for r in refs if r.get("source_name") == "mitre-attack"), "")
    if not tid:
        continue
    if "." in tid:
        parent_id = tid.rsplit(".", 1)[0]
        sub_by_parent[parent_id].append((tid, t["name"]))
    else:
        for phase in t.get("kill_chain_phases", []):
            if phase["kill_chain_name"] == "mitre-attack":
                tac_techs[phase["phase_name"]].append((tid, t["name"]))

# Sort by name (website uses alphabetical order by name)
for tac in tac_techs:
    tac_techs[tac].sort(key=lambda x: x[1])
for parent in sub_by_parent:
    sub_by_parent[parent].sort(key=lambda x: x[0])

lines = []
for shortname, display_name, count in TACTICS:
    lines.append("")
    lines.append("=" * 70)
    lines.append(f"  {display_name.upper()}  ({count} techniques)")
    lines.append("=" * 70)
    for tid, name in tac_techs.get(shortname, []):
        subs = sub_by_parent.get(tid, [])
        sub_count = f" ({len(subs)})" if subs else ""
        lines.append(f"  {tid:<12} {name}{sub_count}")
        for sid, sname in subs:
            lines.append(f"      {sid:<16} {sname}")

output = "\n".join(lines)
with open("attack_map_v2.txt", "w", encoding="utf-8") as f:
    f.write(output)

print(f"Done — {len(lines)} lines written to attack_map_v2.txt")

# Quick summary
total_techs = sum(len(v) for v in tac_techs.values())
total_subs  = sum(len(v) for v in sub_by_parent.values())
print(f"Techniques: {total_techs}  Sub-techniques: {total_subs}")
