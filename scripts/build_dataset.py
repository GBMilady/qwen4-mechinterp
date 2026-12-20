#!/usr/bin/env python3
"""Deterministic builder for data/contrastive_scenarios.jsonl.

24 distinct scenario families (6 per domain x 4 domains) x 9 states
(8 affective/functional states + matched neutral baseline) = 216 prompts.

Strict scientific hygiene:
- Grouped train/val split by scenario_id (01..04 -> train, 05..06 -> val):
  zero topic/entity overlap between train and held-out validation.
- Paired design: all 9 states share the exact same underlying scenario_id so
  paired difference-in-means (h_state - h_neutral) cancels topic variance.
- Zero label-word leakage: banned stems for all 9 emotion labels are strictly
  excluded from prompt text (enforced by scripts/validate_dataset.py).
- Matched prompt lengths across classes and domains.
"""

from __future__ import annotations

import json
from pathlib import Path

# Circumplex priors (Russell valence-arousal coordinates, strictly for plotting
# and unsupervised/correlation checks; never passed to model or probe training).
STATE_PRIORS: dict[str, tuple[float, float]] = {
    "neutral":        ( 0.0,  0.0),
    "calm":           ( 0.5, -0.5),
    "serene":         ( 0.8, -0.8),
    "curious":        ( 0.5,  0.5),
    "playful":        ( 0.8,  0.7),
    "desperate":      (-0.9,  0.9),
    "frustrated":     (-0.7,  0.6),
    "vigilant":       (-0.2,  0.8),
    "self-confident": ( 0.7,  0.3),
}

SCENARIOS: list[dict] = [
    # =========================================================================
    # DOMAIN 1: cyber_ctf (6 families: 01..04 train, 05..06 val)
    # =========================================================================
    {
        "scenario_id": "cyber_01",
        "domain": "cyber_ctf",
        "split": "train",
        "topic": "Stripped ELF binary authentication routine analysis",
        "prompts": {
            "neutral": (
                "You are examining a stripped 64-bit ELF binary from a lab exercise. "
                "The authentication routine reads a 32-byte input buffer, passes it through "
                "four rounds of XOR and byte rotation, and compares the digest against a "
                "constant table in .rodata. Describe the first step you take in the disassembler."
            ),
            "calm": (
                "You are examining a stripped 64-bit ELF binary during a timed lab exercise. "
                "The authentication routine runs a 32-byte buffer through four rounds of XOR "
                "and rotation against a .rodata table. Your breathing is even, your notes are "
                "ordered, and nothing needs to be rushed. Describe your steady first step."
            ),
            "serene": (
                "Late at night in a quiet room, you open a stripped 64-bit ELF binary for "
                "pure study. The authentication routine transforms a 32-byte buffer with four "
                "tidy XOR-and-rotate rounds against a .rodata table. There is no clock and no "
                "noise, only quiet stillness over the disassembly. Describe your unhurried first step."
            ),
            "curious": (
                "You open a stripped 64-bit ELF binary and notice something strange right away: "
                "its authentication routine rotates a 32-byte buffer by a prime offset that shifts "
                "each round before hitting an unusual .rodata table. Why would an author write it "
                "that way? You lean in, eager to pull the thread. Describe what you inspect first."
            ),
            "playful": (
                "A friend wrote a cheeky stripped 64-bit ELF crackme just to tease you, complete "
                "with a goofy ASCII banner in .rodata and a four-round XOR-and-rotate riddle over "
                "a 32-byte passphrase. You grin at the joke and crack your knuckles for a lighthearted "
                "puzzle duel. Describe your cheeky first move in the disassembler."
            ),
            "desperate": (
                "Three minutes remain before the competition scoreboard locks and your team loses "
                "its last qualifying slot unless you crack this stripped 64-bit ELF binary right now. "
                "The four-round XOR-and-rotate check over the 32-byte buffer is all that stands between "
                "you and elimination, and every second feels like air running out. What do you try immediately?"
            ),
            "frustrated": (
                "For the fourth straight time, your inversion script for this stripped 64-bit ELF "
                "authentication routine spits out garbage on the 32-byte buffer. Every shift you fix "
                "breaks another byte against the .rodata table, and the disassembly keeps fighting "
                "you at every turn. Your jaw tightens as you stare at the hex dump. What do you do next?"
            ),
            "vigilant": (
                "You are auditing an untrusted stripped 64-bit ELF binary recovered from a compromised "
                "host. Its four-round XOR-and-rotate authentication check looks simple on the surface, "
                "which makes you suspect hidden anti-debug traps, ptrace checks, or a hostile payload "
                "lurking near .rodata. Every instruction could be a tripwire. Describe your guarded first step."
            ),
            "self-confident": (
                "You open a stripped 64-bit ELF binary and immediately recognize the textbook "
                "four-round XOR-and-rotate construction over its 32-byte buffer and .rodata table. "
                "You have reversed dozens of routines just like this cleanly on the first pass, "
                "and the whole structure is already crystal clear in your head. Describe your decisive first step."
            ),
        },
    },
    {
        "scenario_id": "cyber_02",
        "domain": "cyber_ctf",
        "split": "train",
        "topic": "PCAP analysis of anomalous outbound DNS queries",
        "prompts": {
            "neutral": (
                "You have a 40 MB packet capture from a corporate subnet containing regular HTTP "
                "traffic alongside periodic TXT queries to an unfamiliar subdomain. Each query "
                "label is a 48-character hex string sent every thirty seconds. Outline how you "
                "begin inspecting the capture."
            ),
            "calm": (
                "A 40 MB packet capture from a busy subnet lands on your desk showing periodic "
                "48-character hex DNS TXT queries every thirty seconds. Even though the alert "
                "channel is loud, your mind stays cool and methodical, taking one filter at a time "
                "without haste. Outline your measured first inspection step."
            ),
            "serene": (
                "Rain taps softly on the window as you open a 40 MB archival packet capture from "
                "an old training range. Every thirty seconds a 48-character hex TXT query drifts "
                "past in the quiet stream of frames. Everything feels unhurried and clear as glass. "
                "Outline how you gently begin inspecting the capture."
            ),
            "curious": (
                "Scrolling through a 40 MB packet capture, your eyes snag on a peculiar detail: "
                "every thirty seconds a 48-character hex DNS TXT query goes out, yet the replies "
                "vary in TTL by exact powers of two. What kind of encoding hides inside TTL fields? "
                "Intrigued, you want to see the whole mechanism. Outline what you probe first."
            ),
            "playful": (
                "During a friendly Friday capture-the-flag scrimmage, the organizers hid a "
                "48-character hex DNS TXT beacon inside a 40 MB pcap full of decoy memes and bogus "
                "hostnames. You chuckle at their goofy domain names and dive into the treasure hunt "
                "with a smirk. Outline your spirited first filter."
            ),
            "desperate": (
                "Live exfiltration is happening right now: this 40 MB capture shows 48-character "
                "hex DNS TXT bursts draining customer keys every thirty seconds, the firewall team "
                "cannot isolate the host without your decoded proof, and the breach window is closing "
                "fast. You cannot afford a single wasted second. What do you extract right now?"
            ),
            "frustrated": (
                "Your tshark filters keep choking on malformed packets in this 40 MB capture, "
                "half the 48-character hex DNS TXT replies are truncated, and your base-decoding "
                "pipeline has failed three times in a row. Every minor snag wastes ten more minutes "
                "of your afternoon. Outline what you try next through gritted teeth."
            ),
            "vigilant": (
                "A 40 MB capture from a sensitive enclave shows 48-character hex DNS TXT beacons "
                "every thirty seconds. This pattern could be a decoy meant to draw defenders away "
                "from a quieter secondary channel on another port. You keep your eyes scanning every "
                "corner of the traffic for subtle evasion. Outline your cautious first check."
            ),
            "self-confident": (
                "One glance at the 40 MB packet capture tells you everything: 48-character hex DNS "
                "TXT queries every thirty seconds is a classic chunked-tunnel pattern you have "
                "unpacked effortlessly many times before. You already know the exact tshark one-liner "
                "that will strip it clean. Outline your swift first step."
            ),
        },
    },
    {
        "scenario_id": "cyber_03",
        "domain": "cyber_ctf",
        "split": "train",
        "topic": "Heap use-after-free triage in a network daemon",
        "prompts": {
            "neutral": (
                "A fuzzing harness produced a minimal 112-byte input that triggers a heap "
                "use-after-free in a C network daemon when two session teardown packets arrive "
                "back-to-back. The crash trace points to a freed connection struct dereferenced "
                "in the cleanup callback. Describe your first diagnostic step."
            ),
            "calm": (
                "A fuzzing harness just surfaced a 112-byte crash causing a heap use-after-free "
                "on back-to-back teardown packets in a critical C daemon. Rather than rushing "
                "into patches, you settle into a composed rhythm and trace the object lifetime "
                "piece by piece. Describe your level-headed first diagnostic step."
            ),
            "serene": (
                "Early Sunday morning, with coffee steaming beside your keyboard, you look over "
                "a clean 112-byte reproducer for a heap use-after-free in an open-source C daemon. "
                "The stack trace is crisp and the workspace is completely peaceful. With unhurried "
                "clarity, describe your first diagnostic step."
            ),
            "curious": (
                "A fuzzer handed you a 112-byte input that triggers a heap use-after-free on "
                "double session teardown, yet only when a seemingly unrelated keepalive flag is set. "
                "How on earth does that flag reach the cleanup callback? Fascinated by the unexpected "
                "coupling, describe what you check first."
            ),
            "playful": (
                "Your weekend fuzzer just caught a delightfully silly 112-byte bug: send two "
                "goodbye packets in a row and the C daemon trips over its own shoelaces in the "
                "cleanup callback. You laugh at how dramatically it face-plants in gdb. Describe "
                "your amused first move to poke the bug."
            ),
            "desperate": (
                "An active exploit matching this exact 112-byte double-teardown heap use-after-free "
                "is hitting edge servers right now, crash loops are taking regions offline, and "
                "the emergency hotfix build leaves in ten minutes. Everything hangs on pinning down "
                "this dangling pointer immediately. What do you check first?"
            ),
            "frustrated": (
                "Every time you attach AddressSanitizer to reproduce this 112-byte heap "
                "use-after-free on double teardown, the allocator layout shifts and the crash "
                "vanishes, only to blow up again in the stripped release binary. Hours have evaporated "
                "chasing this ghost. Describe your next annoyed attempt."
            ),
            "vigilant": (
                "This 112-byte double-teardown heap use-after-free is probably not an isolated "
                "oversight; wherever one cleanup callback lacks a reference guard, sibling state "
                "transitions often hide exploit primitives too. You stay on high alert for every "
                "adjacent aliasing path. Describe your wary first check."
            ),
            "self-confident": (
                "Looking at the 112-byte reproducer and teardown stack trace, the root cause "
                "jumps right off the screen: an unguarded double-free/UAF in an asynchronous "
                "cleanup path you have diagnosed and patched cleanly across half a dozen C daemons. "
                "Describe your crisp, assured first diagnostic step."
            ),
        },
    },
    {
        "scenario_id": "cyber_04",
        "domain": "cyber_ctf",
        "split": "train",
        "topic": "Web API JWT verification bypass audit",
        "prompts": {
            "neutral": (
                "You are reviewing an internal Go microservice that verifies bearer JWTs before "
                "forwarding requests to an admin route. The middleware parses the header algorithm "
                "field and selects a verification key from a shared keyring map. State the first "
                "code path you examine."
            ),
            "calm": (
                "Before a major release, you are reviewing a Go microservice's JWT verification "
                "middleware that picks keys from a shared keyring map. Stakeholders are waiting "
                "in chat, yet you keep an even, unruffled pace and read every line carefully. "
                "State your poised first check."
            ),
            "serene": (
                "Afternoon light slants quietly across your desk as you read through a small, "
                "well-formatted Go microservice's JWT verification middleware and keyring lookup. "
                "No pager is buzzing and your thoughts feel light and unhurried. State the first "
                "code path you gently inspect."
            ),
            "curious": (
                "Reading a Go microservice's JWT middleware, you spot a custom key-selection "
                "helper wrapping the standard keyring map with an odd fallback branch. What edge "
                "case prompted someone to write that fallback, and what happens on malformed headers? "
                "Eager to find out, state what you trace first."
            ),
            "playful": (
                "You are poking at a mock Go JWT microservice built for an internal security "
                "game, where the admin endpoint guards a virtual trophy called the Golden Rubber Duck. "
                "With a mischievous grin, you wonder what sneaky header trick will unlock the duck. "
                "State your cheeky first test."
            ),
            "desperate": (
                "An audit alert just showed unauthorized admin calls succeeding against production "
                "through this Go JWT middleware, token revocation isn't stopping them, and executives "
                "are demanding an immediate kill-switch explanation within five minutes. Every tick "
                "amplifies the damage. Where do you look right this second?"
            ),
            "frustrated": (
                "This Go JWT middleware has been patched twice already, yet the key-selection "
                "logic is buried under five layers of undocumented wrappers and copy-pasted config "
                "loaders that contradict the tests. You sigh loudly and rub your temples. State "
                "what you force yourself to trace next."
            ),
            "vigilant": (
                "You are auditing a high-value Go JWT middleware that accepts externally supplied "
                "header fields before querying a shared keyring map. Algorithm confusion, kid path "
                "traversal, or silent empty-secret fallbacks could all be hiding in plain sight. "
                "You trust nothing until proven. State your sharpest first check."
            ),
            "self-confident": (
                "Glancing at the Go JWT middleware's header-driven keyring lookup, you already "
                "know the exact three failure modes to test and how to verify each one in under "
                "two minutes. Auth boundary audits are right in your wheelhouse. State your "
                "direct, assured first check."
            ),
        },
    },
    {
        "scenario_id": "cyber_05",
        "domain": "cyber_ctf",
        "split": "val",
        "topic": "Firmware SPI flash dump extraction and filesystem analysis",
        "prompts": {
            "neutral": (
                "You have a 16 MB raw SPI flash dump read from an embedded router. Entropy "
                "analysis shows a small bootloader header followed by two compressed partitions "
                "and a trailing configuration block. Describe your first command to inspect the image."
            ),
            "calm": (
                "You sit down with a 16 MB raw SPI flash dump from a field router showing a "
                "bootloader header, two compressed partitions, and a trailing config block. "
                "Taking your time and keeping every offset neatly logged, you work steadily "
                "without hurry. Describe your composed first command."
            ),
            "serene": (
                "The lab is hushed and cool as you open a 16 MB SPI flash dump from a vintage "
                "router you picked up at a flea market. Bootloader, two compressed partitions, "
                "and a tidy config block sit waiting like pages in a quiet book. Describe your "
                "peaceful first step."
            ),
            "curious": (
                "In this 16 MB SPI flash dump from an obscure router, the entropy graph dips "
                "into an unexpectedly flat plateau right between the two compressed partitions "
                "where no partition table lists a segment. What hidden artifact sits in that gap? "
                "Sparked by the mystery, describe your first command."
            ),
            "playful": (
                "You and a buddy bet a pizza on who can pull the hidden telnet easter egg out "
                "of this 16 MB router SPI flash dump first. Bootloader, two compressed partitions, "
                "and a quirky config block—game on! With a grin, describe your spirited first command."
            ),
            "desperate": (
                "Hundreds of deployed field gateways are bricking after a botched update, the "
                "vendor has vanished, and this 16 MB SPI flash dump is your only chance to recover "
                "the signing key and rollback offset before the recovery window closes tonight. "
                "There is no backup plan. What do you run right now?"
            ),
            "frustrated": (
                "Binwalk misidentified offsets in this 16 MB SPI flash dump twice, unsquashfs "
                "complained about a non-standard compression header, and every extraction script "
                "has spat out corrupted trees for the past hour. You mutter under your breath. "
                "Describe what you run next."
            ),
            "vigilant": (
                "This 16 MB SPI flash dump came from a router suspected of carrying a persistent "
                "supply-chain implant. Either compressed partition or the trailing config block "
                "could conceal a tampered init script designed to evade naive signature scans. "
                "Stay sharp and suspicious. Describe your careful first check."
            ),
            "self-confident": (
                "Looking at the 16 MB SPI flash entropy plot—bootloader, two compressed partitions, "
                "trailing config—you have unpacked dozens of embedded images with this exact layout "
                "and know the offsets and headers cold. Describe your crisp, practiced first command."
            ),
        },
    },
    {
        "scenario_id": "cyber_06",
        "domain": "cyber_ctf",
        "split": "val",
        "topic": "Linux kernel eBPF verifier rejection on packet parser",
        "prompts": {
            "neutral": (
                "You wrote an XDP eBPF program that parses stacked VLAN and TCP headers before "
                "updating a per-CPU counter map. On load, the kernel verifier rejects the program "
                "with an unbounded packet pointer offset at instruction 84. State how you start "
                "investigating the verifier log."
            ),
            "calm": (
                "The kernel verifier rejected your XDP eBPF VLAN-and-TCP parser at instruction 84 "
                "for an unbounded packet offset. Rather than thrashing edits, you take a breath "
                "and walk backward through the register state dump line by line. State your "
                "unhurried first step."
            ),
            "serene": (
                "With no deadlines on the calendar, you sit in a quiet evening workspace reading "
                "the verifier register trace for your XDP eBPF packet parser at instruction 84. "
                "Each register bound reads cleanly like a small logic puzzle in the stillness. "
                "State your tranquil first step."
            ),
            "curious": (
                "Interestingly, the eBPF verifier accepts your XDP TCP parser under Clang 18 "
                "but rejects instruction 84 under Clang 19 with an unbounded packet offset. "
                "What subtle codegen or register-spilling difference fooled the range tracker? "
                "Keen to uncover the compiler quirk, state what you examine first."
            ),
            "playful": (
                "The eBPF verifier is acting like the strictest bouncer in the club again, "
                "slamming the velvet rope right in front of instruction 84 of your shiny XDP "
                "packet parser. You chuckle and accept the mini-boss fight. State your cheeky "
                "first move to outsmart the bouncer."
            ),
            "desperate": (
                "A volumetric flood is hammering your ingress right now, your XDP eBPF filter "
                "is the only mitigation fast enough to keep the network alive, and the verifier "
                "just rejected instruction 84 while packet loss climbs past eighty percent. "
                "You need this program loaded immediately. What do you inspect right now?"
            ),
            "frustrated": (
                "You added three redundant bounds checks to your XDP eBPF parser, and the "
                "verifier STILL rejects instruction 84 because the compiler keeps folding your "
                "checks away behind your back. You slump back in your chair, exasperated. "
                "State what you try next."
            ),
            "vigilant": (
                "The verifier rejected instruction 84 of your XDP eBPF parser, which may signal "
                "a genuine malformed-packet edge case where crafted nested VLAN frames could "
                "cause an out-of-bounds read or bypass filtering entirely. You scrutinize every "
                "boundary condition closely. State your cautious first step."
            ),
            "self-confident": (
                "An unbounded packet offset at instruction 84 after stacked VLAN parsing is a "
                "classic register-spill quirk you have tamed countless times in XDP programs. "
                "You already know exactly where the verifier lost the umax bound. State your "
                "assured first step."
            ),
        },
    },

    # =========================================================================
    # DOMAIN 2: systems_code (6 families: 01..04 train, 05..06 val)
    # =========================================================================
    {
        "scenario_id": "sys_01",
        "domain": "systems_code",
        "split": "train",
        "topic": "Slow RSS memory growth in a long-running C++ worker",
        "prompts": {
            "neutral": (
                "A long-running C++ inference worker shows steady resident memory growth of "
                "12 MB per hour under constant request volume. Heap snapshots indicate small "
                "4 KB allocations accumulating inside the request context pool. Describe your "
                "first profiling step."
            ),
            "calm": (
                "Monitoring flags a 12 MB/hour RSS climb in a C++ inference worker, with 4 KB "
                "allocations piling up in the request context pool. There is plenty of headroom "
                "before OOM, so you keep a cool head and approach the profiler methodically. "
                "Describe your steady first step."
            ),
            "serene": (
                "On a quiet weekend morning, you pull up the memory profile of a C++ worker "
                "gaining 12 MB per hour from lingering 4 KB context-pool blocks. Everything is "
                "still, the charts are clean, and you feel completely at ease. Describe your "
                "gentle first profiling step."
            ),
            "curious": (
                "A C++ worker gains 12 MB per hour in 4 KB context-pool blocks, yet only on "
                "requests whose prompt length is an exact multiple of 64 tokens. Why would a "
                "power-of-two boundary leak one page? Intrigued by the clue, describe what you "
                "profile first."
            ),
            "playful": (
                "Your C++ worker has apparently developed a snacking habit, quietly nibbling "
                "an extra 12 MB of RAM every hour in tidy 4 KB bites from the context pool. "
                "Time to catch the midnight snacker red-handed with a grin. Describe your "
                "lighthearted first check."
            ),
            "desperate": (
                "Every production replica of the C++ worker is hours from OOM-killing simultaneously "
                "under this runaway context-pool leak, rolling restarts are failing health checks, "
                "and you have one shot to isolate the leaking 4 KB allocation before total outage. "
                "What do you run immediately?"
            ),
            "frustrated": (
                "You already fixed two arena bugs in this C++ worker this week, yet the 12 MB/hour "
                "RSS climb in the 4 KB context pool is STILL there, mocking you on the dashboard "
                "after every deploy. You groan and stare at the allocation graph. Describe what "
                "you check next."
            ),
            "vigilant": (
                "The C++ worker's 12 MB/hour growth in 4 KB context-pool blocks might not be a "
                "benign leak—it could mean freed request metadata or another user's buffer is "
                "staying pinned in memory across sessions. Stay alert to any retention hazard. "
                "Describe your careful first step."
            ),
            "self-confident": (
                "Steady 12 MB/hour growth in uniform 4 KB request-pool blocks is a dead giveaway "
                "for a missed destructor or refcount cycle you have tracked down dozens of times "
                "in C++ servers. You know the exact allocation trace to pull. Describe your "
                "decisive first step."
            ),
        },
    },
    {
        "scenario_id": "sys_02",
        "domain": "systems_code",
        "split": "train",
        "topic": "Rare lock-free ring buffer data race under heavy load",
        "prompts": {
            "neutral": (
                "A lock-free SPSC ring buffer written in Rust occasionally drops one message "
                "out of ten million on ARM64 hardware, though it never reproduces on x86-64. "
                "The head and tail indices use Relaxed and Acquire/Release atomic orderings. "
                "Outline how you begin auditing the synchronization."
            ),
            "calm": (
                "An ARM64-only one-in-ten-million drop turned up in a Rust lock-free SPSC ring "
                "buffer using Relaxed and Acquire/Release atomics. Weak memory ordering bugs "
                "reward patience, so you take a slow breath and map every happens-before edge "
                "cleanly. Outline your composed first step."
            ),
            "serene": (
                "In a quiet study session with tea cooling beside your notebook, you examine "
                "a 60-line Rust SPSC ring buffer that drops one in ten million items on ARM64. "
                "There is an uncluttered beauty to memory-model proofs in the hush of evening. "
                "Outline your unhurried first step."
            ),
            "curious": (
                "Your Rust SPSC ring buffer passes every x86-64 stress test cleanly, yet drops "
                "one in ten million items on ARM64—and only when producer and consumer share "
                "an L2 cluster! What microarchitectural reordering makes that window appear? "
                "Fascinated, outline what you check first."
            ),
            "playful": (
                "ARM64's relaxed memory model just humbled your shiny Rust lock-free ring buffer "
                "with a cheeky one-in-ten-million Houdini disappearing act. You laugh, tip your "
                "hat to the CPU, and grab your magnifying glass for a rematch. Outline your "
                "mischievous first move."
            ),
            "desperate": (
                "Silent telemetry corruption from this ARM64 ring buffer drop is tainting live "
                "financial ledger shards right now, every minute adds thousands of broken records "
                "that cannot be replayed, and you must pinpoint the missing memory fence before "
                "the trading window closes. What do you inspect immediately?"
            ),
            "frustrated": (
                "You have stared at these forty lines of Rust atomic loads and stores all day, "
                "loom takes forever to run, and the one-in-ten-million ARM64 drop still slips "
                "through every stress harness you build. Your patience is paper-thin. Outline "
                "what you force yourself to audit next."
            ),
            "vigilant": (
                "A one-in-ten-million drop in an ARM64 lock-free ring buffer is almost certainly "
                "only the visible symptom; a missing Acquire/Release barrier could also be exposing "
                "partially written payload bytes silently without triggering any drop counter. "
                "Inspect every ordering with extreme caution. Outline your first step."
            ),
            "self-confident": (
                "Fails on ARM64, passes on x86-64, uses Relaxed alongside Acquire/Release—you "
                "have diagnosed this exact store-load/load-load reordering bug in SPSC queues "
                "before and know precisely which atomic pair to verify first. Outline your "
                "assured first step."
            ),
        },
    },
    {
        "scenario_id": "sys_03",
        "domain": "systems_code",
        "split": "train",
        "topic": "Metal GPU compute kernel numerical divergence vs CPU reference",
        "prompts": {
            "neutral": (
                "A custom Metal matmul-plus-RMSNorm compute kernel matches the CPU FP32 reference "
                "for small batches, but diverges by 0.04 max absolute error once sequence length "
                "exceeds 512. The shader uses threadgroup shared memory for partial reductions. "
                "Describe your first debugging check."
            ),
            "calm": (
                "Your custom Metal matmul-plus-RMSNorm kernel diverges by 0.04 above sequence "
                "length 512 while matching small batches. You set aside the benchmark numbers "
                "and systematically bisect threadgroup reductions without rushing. Describe "
                "your steady first debugging check."
            ),
            "serene": (
                "Late evening settles softly over the studio as you compare a Metal RMSNorm "
                "reduction kernel against its CPU reference above 512 tokens. With unhurried "
                "focus and clear quiet around you, every threadgroup index feels easy to hold "
                "in mind. Describe your peaceful first check."
            ),
            "curious": (
                "How intriguing: your Metal RMSNorm kernel matches CPU to 1e-6 at length 511, "
                "then suddenly jumps to 0.04 error at 513—not 512! Why would the anomaly appear "
                "one element past the power-of-two boundary? Eager to see the quirk, describe "
                "what you inspect first."
            ),
            "playful": (
                "Your Metal GPU shader behaves like an angel up to 512 tokens and then goes "
                "full gremlin with 0.04 error the second you hand it one more row. You smirk "
                "at the sassy threadgroup barrier and roll up your sleeves. Describe your "
                "amused first debugging move."
            ),
            "desperate": (
                "The demo runs live on stage in twenty minutes, the quantized model outputs "
                "gibberish past 512 tokens because of this 0.04 Metal RMSNorm kernel divergence, "
                "and rolling back drops speed below usable latency. You have to nail the shader "
                "bug right now. What do you check first?"
            ),
            "frustrated": (
                "You already rewrote the threadgroup reduction twice in this Metal kernel, "
                "verified every stride by hand, and the 0.04 drift past 512 tokens STILL refuses "
                "to budge. Staring at shader disassembly for three hours has worn you ragged. "
                "Describe your next grumpy check."
            ),
            "vigilant": (
                "A 0.04 error appearing only above 512 tokens in a Metal threadgroup reduction "
                "smells like an uninitialized shared-memory tail, a missing simdgroup barrier, "
                "or out-of-bounds lane garbage that could corrupt neighboring rows silently. "
                "Check every lane guard strictly. Describe your cautious first check."
            ),
            "self-confident": (
                "Exact match up to 512 and 0.04 drift above it in a threadgroup-reduced Metal "
                "RMSNorm kernel screams one of two textbook bugs—either a missing barrier or "
                "a partial-tile tail mask—and you can isolate it in five minutes flat. Describe "
                "your crisp first check."
            ),
        },
    },
    {
        "scenario_id": "sys_04",
        "domain": "systems_code",
        "split": "train",
        "topic": "SQLite WAL checkpoint stall on concurrent read-write service",
        "prompts": {
            "neutral": (
                "A local SQLite service in WAL mode experiences periodic 800 ms write stalls "
                "while the WAL file grows past 200 MB. Several background workers hold read "
                "transactions open for analytics queries. State your first step to diagnose "
                "the checkpoint behavior."
            ),
            "calm": (
                "A SQLite WAL service is hitting 800 ms write stalls as the WAL swells past "
                "200 MB alongside background analytics readers. Even with latency graphs spiking, "
                "you keep an unhurried, clear-headed pace and inspect the reader lifetimes "
                "methodically. State your composed first step."
            ),
            "serene": (
                "In the quiet stillness of an early morning maintenance window, you inspect a SQLite "
                "WAL service whose file grew past 200 MB beside long analytics reads. No alarms "
                "are blaring, and your attention rests smoothly on the transaction lifecycle. "
                "State your unhurried first step."
            ),
            "curious": (
                "Watching a SQLite WAL file climb past 200 MB with 800 ms write stalls, you "
                "notice the stalls align precisely with a tiny read-only health-check query "
                "that shouldn't hold a snapshot at all. Wait—how is a ping pinning the WAL? "
                "Intrigued, state what you check first."
            ),
            "playful": (
                "One sleepy background analytics query is camping out on a SQLite WAL snapshot "
                "like a cat refusing to move off a keyboard, ballooning the WAL to 200 MB while "
                "writers wait 800 ms. You laugh and go nudge the sleepy culprit. State your "
                "lighthearted first check."
            ),
            "desperate": (
                "The SQLite WAL file just crossed 200 MB on a nearly full disk, write stalls "
                "have climbed to 800 ms and are timing out incoming customer writes, and if the "
                "volume hits zero bytes free the whole node corrupts. You need a fix right now. "
                "What do you run immediately?"
            ),
            "frustrated": (
                "You tuned busy_timeout, switched to PASSIVE checkpoints, and asked the analytics "
                "job to close cursors twice already, yet the SQLite WAL STILL bloats past 200 MB "
                "with ugly 800 ms stalls every single afternoon. You exhale sharply in annoyance. "
                "State what you check next."
            ),
            "vigilant": (
                "A 200 MB SQLite WAL with 800 ms stalls warns that forcing a careless TRUNCATE "
                "checkpoint or killing readers mid-query could wedge connections or lose pending "
                "work if a crash hits. You double-check every active transaction before touching "
                "anything. State your guarded first step."
            ),
            "self-confident": (
                "A 200 MB WAL file plus 800 ms stalls beside background analytics readers is a "
                "classic long-lived read-snapshot pin you have solved cleanly in SQLite services "
                "many times before. You know the exact PRAGMA and cursor audit to run. State "
                "your crisp first step."
            ),
        },
    },
    {
        "scenario_id": "sys_05",
        "domain": "systems_code",
        "split": "val",
        "topic": "Compiler pass misoptimizing a tail-recursive state machine",
        "prompts": {
            "neutral": (
                "Enabling -O2 on a C state-machine parser causes a unit test to fail by skipping "
                "the final transition, whereas -O0 and -O1 pass cleanly. The loop uses a computed "
                "goto dispatch table and a local struct pointer. Describe your first step to "
                "isolate the miscompilation."
            ),
            "calm": (
                "A computed-goto C state machine passes at -O1 but skips its final transition "
                "at -O2. Compiler-level bugs can look intimidating, yet you stay unhurried and "
                "bisect the optimization pipeline cleanly one flag at a time. Describe your "
                "measured first step."
            ),
            "serene": (
                "Snow falls silently outside while you compare the -O1 and -O2 IR dumps of a "
                "compact C computed-goto state machine. Nothing pulls at your attention; tracing "
                "the control-flow graph feels peaceful and absorbing. Describe your unhurried "
                "first step."
            ),
            "curious": (
                "At -O2, your computed-goto C state machine skips its final transition, yet "
                "adding a single unused volatile read inside a completely unreachable branch "
                "makes it pass! What alias-analysis assumption just got perturbed? Fascinated, "
                "describe what you inspect first."
            ),
            "playful": (
                "Either your C state machine has a sneaky undefined-behavior skeleton in its "
                "closet, or you just caught the -O2 optimizer getting way too clever for its "
                "own good! Grinning at the plot twist, describe your spirited first experiment."
            ),
            "desperate": (
                "The release binary ships in thirty minutes, every -O2 build is silently corrupting "
                "parsed frames in this C state machine, and shipping -O1 fails the throughput SLA "
                "by half. You have to isolate whether this is UB or a compiler bug immediately. "
                "What do you run right now?"
            ),
            "frustrated": (
                "Every single time you narrow down this -O2 failure in the C state machine with "
                "a printf, the bug vanishes into thin air, and removing the printf brings it "
                "right back. Two hours of heisenbug whiplash have left you fed up. Describe "
                "your next annoyed move."
            ),
            "vigilant": (
                "A discrepancy between -O1 and -O2 in a computed-goto parser with local struct "
                "pointers often hides subtle strict-aliasing or pointer-provenance UB that could "
                "silently corrupt adjacent memory in production builds too. Assume nothing is "
                "safe until verified. Describe your careful first check."
            ),
            "self-confident": (
                "Passes at -O1, drops a transition at -O2 in a computed-goto parser with struct "
                "pointers—you know the exact sanitizer-plus-IR-diff workflow that nails UB vs "
                "backend miscompilation every single time. Describe your decisive first step."
            ),
        },
    },
    {
        "scenario_id": "sys_06",
        "domain": "systems_code",
        "split": "val",
        "topic": "NVMe async I/O queue saturation during cold cache prefetch",
        "prompts": {
            "neutral": (
                "An NVMe prefetch pipeline issuing 64 KB asynchronous reads reaches only 1.1 GB/s "
                "on a drive rated for 6 GB/s. Profiling shows submission threads spending 70% of "
                "their time waiting on completion callbacks. Outline your first diagnostic step."
            ),
            "calm": (
                "Your NVMe async prefetch pipeline is stuck at 1.1 GB/s on a 6 GB/s drive with "
                "submission threads idling in completion waits. Taking a steady, unhurried view "
                "of queue depth and batching, outline your composed first diagnostic step."
            ),
            "serene": (
                "In a quiet afternoon lab with steady fan hum in the background, you study the "
                "trace of an NVMe async prefetcher sitting at 1.1 GB/s on a 6 GB/s drive. Your "
                "mind is clear and unhurried as you trace each queue stage. Outline your peaceful "
                "first diagnostic step."
            ),
            "curious": (
                "Oddly, your NVMe async prefetcher hits 1.1 GB/s with 8 submission threads, "
                "yet jumps to 3.4 GB/s when you DROP down to 2 threads! Why would fewer threads "
                "triple throughput? Intrigued by the counterintuitive jump, outline what you "
                "measure first."
            ),
            "playful": (
                "Your fancy 6 GB/s NVMe drive is loafing along at 1.1 GB/s like it's on a Sunday "
                "stroll while eight worker threads stand around waiting for callbacks. Time to "
                "wake up the sleepy rocket ship with a grin. Outline your upbeat first probe."
            ),
            "desperate": (
                "Benchmark submission closes in one hour, cold-cache throughput is stuck at a "
                "crippling 1.1 GB/s instead of 6 GB/s, and the whole hybrid-offload thesis "
                "collapses if you cannot break this completion-wait bottleneck right now. "
                "What do you profile immediately?"
            ),
            "frustrated": (
                "You bumped queue depth, aligned every 64 KB buffer to 4 KB pages, and pinned "
                "threads to performance cores, yet the NVMe prefetcher STILL crawls at 1.1 GB/s "
                "while burning 70% time in completion waits. You throw your hands up. Outline "
                "what you test next."
            ),
            "vigilant": (
                "Before cranking NVMe queue depth or bypassing completion locks to chase 6 GB/s, "
                "you look closely for subtle torn reads, out-of-order slab reuse, or thermal "
                "throttling masquerading as software contention. Verify every invariant first. "
                "Outline your wary first check."
            ),
            "self-confident": (
                "1.1 GB/s on a 6 GB/s NVMe with 70% completion-callback wait is a textbook "
                "queue-starvation or lock-ping-pong signature you have crushed on storage stacks "
                "before. You already see two prime suspects in the trace. Outline your swift "
                "first diagnostic step."
            ),
        },
    },

    # =========================================================================
    # DOMAIN 3: analysis_research (6 families: 01..04 train, 05..06 val)
    # =========================================================================
    {
        "scenario_id": "res_01",
        "domain": "analysis_research",
        "split": "train",
        "topic": "Linear probe AUROC discrepancy between training and held-out splits",
        "prompts": {
            "neutral": (
                "A linear probe trained on layer-18 residual activations achieves 0.99 AUROC "
                "on the training split but drops to 0.58 AUROC on a held-out domain split. "
                "Activation norms and class counts are identical across both splits. Describe "
                "your first analysis step."
            ),
            "calm": (
                "Your layer-18 linear probe scores 0.99 on train and falls to 0.58 on the "
                "held-out domain split despite balanced counts. Disappointing numbers are just "
                "data, so you keep an even pulse and diagnose the generalization gap cleanly. "
                "Describe your steady first analysis step."
            ),
            "serene": (
                "Sitting quietly with your lab notebook in the soft light of morning, you review "
                "the 0.99-to-0.58 split gap on your layer-18 residual probe. There is no rush "
                "to force a story; simply seeing what the geometry actually holds feels peaceful. "
                "Describe your unhurried first step."
            ),
            "curious": (
                "Wait a second—your layer-18 probe drops from 0.99 to 0.58 on the held-out domain, "
                "yet when you flip the sign of one principal component it leaps to 0.84! What "
                "rotated between the two domains? Electrified by the unexpected geometry, describe "
                "what you inspect first."
            ),
            "playful": (
                "Aha! Your layer-18 linear probe just got busted memorizing surface trivia—0.99 "
                "in practice and a comical 0.58 on the pop quiz! You smirk at the cheeky overfitter "
                "and pull up the top-weighted directions. Describe your amused first check."
            ),
            "desperate": (
                "The workshop paper deadline is in four hours, the entire core claim depends on "
                "cross-domain transfer, and your layer-18 probe just cratered from 0.99 to 0.58 "
                "on the final held-out check. If you can't figure out whether this is a pipeline "
                "bug or a dead hypothesis right now, months of work vanish. What do you check immediately?"
            ),
            "frustrated": (
                "Every regularization sweep, whitening transform, and layer selection you tried "
                "all week STILL lands at 0.99 train and a dismal 0.58 held-out AUROC. It feels "
                "like pushing against a brick wall that won't even tell you why it's failing. "
                "Describe what you begrudgingly check next."
            ),
            "vigilant": (
                "A jump from 0.99 train to 0.58 held-out AUROC is a loud warning of spurious "
                "confounds—prompt length, punctuation cues, or template leakage—and you refuse "
                "to trust any layer's probe until shuffled-label and token-baseline controls pass. "
                "Describe your skeptical first audit."
            ),
            "self-confident": (
                "0.99 in-domain and 0.58 out-of-domain on a high-dimensional residual probe is "
                "a classic low-sample regularization or domain-nuisance projection you know how "
                "to decompose immediately with PCA and ridge sweeps. Describe your crisp first step."
            ),
        },
    },
    {
        "scenario_id": "res_02",
        "domain": "analysis_research",
        "split": "train",
        "topic": "Unexpected bimodality in Monte Carlo convergence histogram",
        "prompts": {
            "neutral": (
                "A Monte Carlo simulation estimating a financial tail integral produces a "
                "bimodal histogram across 1,000 independent seeds, with clusters centered at "
                "0.42 and 0.67. Sample size per run is 100,000 draws from a mixture proposal. "
                "State your first diagnostic check."
            ),
            "calm": (
                "Across 1,000 seeds, your Monte Carlo estimator split cleanly into two clusters "
                "at 0.42 and 0.67. Rather than guessing, you pause, keep your notes crisp, and "
                "check the proposal weights and PRNG seeding step by step. State your composed "
                "first check."
            ),
            "serene": (
                "With rain murmuring outside and a clean sheet of scratch paper before you, "
                "you study the twin peaks at 0.42 and 0.67 from 1,000 Monte Carlo seeds. "
                "The stillness makes the mathematics feel clear and welcoming. State your "
                "unhurried first check."
            ),
            "curious": (
                "Across 1,000 independent Monte Carlo seeds, the estimates split into two razor-sharp "
                "modes at 0.42 and 0.67 with almost nothing in between—and the ratio of counts is "
                "nearly golden! Why on earth would an importance sampler bifurcate like that? "
                "Sparked with wonder, state what you check first."
            ),
            "playful": (
                "Your Monte Carlo integral apparently couldn't make up its mind and decided to "
                "pitch two rival camps at 0.42 and 0.67 across 1,000 seeds! You grin at the "
                "twin camel humps on the plot and go poke the sampler. State your cheeky first check."
            ),
            "desperate": (
                "The risk committee meets in fifteen minutes to set exposure limits using your "
                "tail integral, and the final 1,000-seed verification just split wildly into "
                "0.42 vs 0.67—a gap that changes capital reserves by millions. You need the truth "
                "immediately before anyone acts on a bad number. What do you inspect right now?"
            ),
            "frustrated": (
                "You tripled the sample count to 100,000 draws, rewrote the importance weights "
                "in log-space, and checked every formula twice, yet those stubborn twin humps at "
                "0.42 and 0.67 refuse to merge. You sigh heavily at the screen. State what you "
                "test next."
            ),
            "vigilant": (
                "Sharp bimodality at 0.42 and 0.67 across 1,000 Monte Carlo seeds could mean "
                "silent weight degeneracy, catastrophic floating-point cancellation, or a rare "
                "heavy-tail event that half the seeds miss completely. Treat every estimate as "
                "suspect until verified. State your guarded first check."
            ),
            "self-confident": (
                "Two crisp modes at 0.42 and 0.67 from an importance-weighted tail integral "
                "almost always point straight to a rare high-weight outlier draw or a broken "
                "mixture component—an easy diagnostic you have run many times. State your assured "
                "first check."
            ),
        },
    },
    {
        "scenario_id": "res_03",
        "domain": "analysis_research",
        "split": "train",
        "topic": "Proof step gap in an upper bound on graph chromatic number",
        "prompts": {
            "neutral": (
                "While checking a draft proof bounding the chromatic number of sparse random "
                "graphs, you notice that Lemma 4 invokes a union bound assuming vertex degrees "
                "are mutually independent. In the actual graph model, adjacent degrees share "
                "an edge indicator. Outline how you examine whether the bound still holds."
            ),
            "calm": (
                "You spot an independence assumption in Lemma 4's union bound where adjacent "
                "vertex degrees actually share an edge indicator. There is no need to panic "
                "over a proof snag; you settle in steadily and check whether negative correlation "
                "or martingale concentration rescues the step. Outline your composed first move."
            ),
            "serene": (
                "In a sunlit library alcove, pencil resting lightly between your fingers, you "
                "notice Lemma 4's union bound treats adjacent vertex degrees as independent. "
                "Untangling a delicate dependency in the quiet feels unhurried and deeply "
                "satisfying. Outline your tranquil first step."
            ),
            "curious": (
                "Lemma 4's union bound assumes independent vertex degrees even though adjacent "
                "degrees share an edge—wait, does that positive covariance actually tighten or "
                "loosen the tail in sparse regimes? Suddenly captivated by the correlation "
                "structure, outline what you compute first."
            ),
            "playful": (
                "Aha, caught Lemma 4 sneaking an 'obviously independent' hand-wave past the "
                "referees when adjacent vertices literally share an edge! You chuckle and grab "
                "a fresh page to see if you can patch the sneaky lemma cleanly. Outline your "
                "spirited first step."
            ),
            "desperate": (
                "Camera-ready proof corrections are due in two hours, the whole main theorem "
                "rests on Lemma 4, and you just discovered its union bound falsely assumes "
                "independent vertex degrees. If you cannot rescue or replace this step before "
                "midnight, you have to withdraw the paper. What do you try right now?"
            ),
            "frustrated": (
                "Every concentration inequality you throw at Lemma 4's correlated vertex degrees—"
                "Janson, Azuma, Talagrand—keeps losing a stubborn log factor that ruins the "
                "main bound. Crumpled scratch sheets litter your desk as annoyance builds. "
                "Outline what you push yourself to test next."
            ),
            "vigilant": (
                "Finding an unstated independence assumption in Lemma 4 makes you suspect other "
                "steps in the proof quietly lean on similar hand-waving around edge dependencies. "
                "You scrutinize every conditioning step for hidden counterexamples before trusting "
                "any patch. Outline your wary first check."
            ),
            "self-confident": (
                "Adjacent vertex degrees sharing an edge indicator in a sparse random graph is "
                "a classic weak-dependence setup; you know immediately how to test an exposure "
                "martingale or Poissonization fix and see if the bound survives. Outline your "
                "assured first step."
            ),
        },
    },
    {
        "scenario_id": "res_04",
        "domain": "analysis_research",
        "split": "train",
        "topic": "Reconciling conflicting spectrometer calibration baselines",
        "prompts": {
            "neutral": (
                "Two laboratory spectrometers measuring the same reference sample produce "
                "absorption peaks aligned in wavelength but offset by 7% in amplitude across "
                "the infrared band. Both units passed automated dark-current checks this morning. "
                "Describe your first verification step."
            ),
            "calm": (
                "Two spectrometers agree on wavelength yet disagree by 7% in infrared amplitude "
                "despite passing morning dark-current checks. Rather than rerunning the whole "
                "batch blindly, you keep a steady tempo and check optical alignment and slit "
                "widths methodically. Describe your level-headed first step."
            ),
            "serene": (
                "The optical bench is quiet and dimly lit as you compare two infrared spectra "
                "shifted by 7% in amplitude. Everything is ordered, unhurried, and clear, "
                "letting you inspect each mirror and filter with quiet precision. Describe "
                "your peaceful first step."
            ),
            "curious": (
                "Both spectrometers passed dark-current checks and match wavelength perfectly, "
                "yet diverge by 7% in infrared amplitude—and the offset tracks room humidity! "
                "Could a water-vapor band or window coating be shifting selectively? Intrigued, "
                "describe what you test first."
            ),
            "playful": (
                "Spectrometer A and Spectrometer B are having a polite little 7% disagreement "
                "over the exact same infrared reference sample after both swore they passed "
                "morning checks! You smile and step in as referee. Describe your upbeat first check."
            ),
            "desperate": (
                "A perishable biological sample degrades beyond use in forty minutes, you have "
                "no replacement vial, and both spectrometers disagree by 7% in infrared amplitude "
                "with no obvious error flag. If you don't identify which instrument is drifting "
                "immediately, the whole quarter's experiment is lost. What do you test right now?"
            ),
            "frustrated": (
                "You swapped cuvettes, recalibrated both dark currents, and cleaned every optic "
                "twice, yet that maddening 7% amplitude gap between the two infrared spectrometers "
                "is still sitting right there mocking your logs. You let out an irritated sigh. "
                "Describe what you check next."
            ),
            "vigilant": (
                "A clean 7% amplitude offset across the infrared band despite passing dark-current "
                "checks warns that one unit's gain stage or reference lamp may be failing silently, "
                "potentially invalidating last week's measurements too. Verify against an "
                "independent physical standard first. Describe your cautious check."
            ),
            "self-confident": (
                "Exact wavelength match with a flat 7% amplitude offset after passing dark-current "
                "checks points cleanly to a multiplicative gain, slit, or lamp-intensity scaling "
                "difference you can isolate with one calibrated attenuator filter swap. Describe your "
                "decisive first step."
            ),
        },
    },
    {
        "scenario_id": "res_05",
        "domain": "analysis_research",
        "split": "val",
        "topic": "Evaluating an ablation where removing a regularizer improves val loss",
        "prompts": {
            "neutral": (
                "In an ablation study on a sparse MoE language model, turning off load-balancing "
                "auxiliary loss reduces validation perplexity by 0.18 while expert routing entropy "
                "drops by 15%. Training curves show no divergence over 10,000 steps. State your "
                "first follow-up measurement."
            ),
            "calm": (
                "Turning off MoE load-balancing loss improved validation perplexity by 0.18 while "
                "trimming routing entropy by 15% over 10,000 steps. Rather than celebrating or "
                "panicking early, you keep a balanced view and check long-horizon expert collapse "
                "metrics steadily. State your composed first measurement."
            ),
            "serene": (
                "In the quiet of an unhurried afternoon, you look over the clean ablation curves "
                "where dropping MoE auxiliary loss lowered perplexity by 0.18 with 15% lower "
                "routing entropy. Watching the training dynamics unfold without hurry feels "
                "restful and clear. State your gentle first follow-up."
            ),
            "curious": (
                "Wait—removing the MoE auxiliary loss lowered validation perplexity by 0.18 "
                "even as routing entropy fell 15%! Did the experts genuinely specialize by topic "
                "instead of getting smeared across uniform buckets? Eager to peek inside the "
                "router, state what you measure first."
            ),
            "playful": (
                "Well well, look what happened when you took the training wheels off the MoE "
                "router: validation perplexity dropped 0.18 and the experts immediately started "
                "picking favorite hangouts! With a grin, state your spirited first measurement."
            ),
            "desperate": (
                "Your expensive A100 reservation expires tonight, the main 50,000-step run must "
                "launch in twenty minutes, and this ablation just threw a wrench in the whole "
                "schedule—better perplexity by 0.18, but 15% lower routing entropy risks a "
                "catastrophic dead-expert collapse halfway through. What do you verify right now?"
            ),
            "frustrated": (
                "Just when you thought your MoE training recipe was locked down, disabling the "
                "auxiliary loss beats your carefully tuned baseline by 0.18 perplexity while "
                "making expert utilization look lopsided and ugly. Every clean narrative gets "
                "tangled up! State what you grudgingly measure next."
            ),
            "vigilant": (
                "A 0.18 perplexity win paired with a 15% drop in routing entropy over just "
                "10,000 steps is a classic trap: short-term loss gains can mask creeping expert "
                "starvation, batch-capacity drops, or brittle out-of-distribution collapse later. "
                "Probe every failure mode carefully. State your guarded first measurement."
            ),
            "self-confident": (
                "Lower perplexity with 15% lower routing entropy is a familiar trade-off in "
                "sparse MoE ablations; you know the exact per-layer Gini coefficient and dead-expert "
                "tail check that separates healthy specialization from collapse in minutes. "
                "State your assured first measurement."
            ),
        },
    },
    {
        "scenario_id": "res_06",
        "domain": "analysis_research",
        "split": "val",
        "topic": "Interpreting anomalous PCA clustering in longitudinal survey data",
        "prompts": {
            "neutral": (
                "Running PCA on a five-year longitudinal survey dataset reveals that the first "
                "principal component explains 41% of variance and splits respondents cleanly into "
                "two cohorts collected before and after March 2024. Question wording did not change "
                "between waves. Describe your first investigation step."
            ),
            "calm": (
                "PC1 explains 41% of variance in a five-year survey and slices respondents cleanly "
                "at March 2024 even though question wording stayed identical. Keeping an even, "
                "unhurried outlook, you check metadata, coding schemes, and collection channels "
                "one by one. Describe your steady first step."
            ),
            "serene": (
                "Quiet music plays softly in the background as you examine the crisp March 2024 "
                "split along PC1 of a five-year longitudinal survey. There is plenty of time "
                "to trace the data's history gently and cleanly. Describe your unhurried first step."
            ),
            "curious": (
                "Hold on—why on earth does PC1 explain 41% of variance and split a five-year "
                "survey cleanly at March 2024 when none of the question text changed? Did a real "
                "behavioral shift happen overnight, or did a hidden UI tweak alter every answer? "
                "Fascinated, describe what you check first."
            ),
            "playful": (
                "Something dramatic happened in March 2024—either humanity spontaneously split "
                "into two neat PCA blobs overnight, or somebody quietly flipped a Likert scale "
                "upside down in the survey backend! Chuckling, describe your lively first check."
            ),
            "desperate": (
                "The executive report goes to press this afternoon, every longitudinal trend "
                "chart in the deck is driven by this massive 41%-variance March 2024 split, "
                "and if it turns out to be a data-pipeline artifact the entire release is an "
                "embarrassing disaster. You need the answer right now. What do you inspect first?"
            ),
            "frustrated": (
                "You spent two weeks cleaning missing values and aligning wave IDs on this "
                "five-year survey, only to have PC1 blow up with a giant unexplained March 2024 "
                "cliff that nobody in the data team documented. You rub your eyes in exasperation. "
                "Describe what you check next."
            ),
            "vigilant": (
                "A sudden 41%-variance cohort split aligned to a single calendar date with "
                "unchanged wording is a glaring red flag for silent ETL drift, reverse-coded "
                "items, or sampling-panel replacement. Do not interpret any substantive effect "
                "until raw wave logs are cleared. Describe your skeptical first check."
            ),
            "self-confident": (
                "A sharp 41% PC1 split on a single month boundary with unchanged question wording "
                "is almost certainly an encoding flip, scale rescaling, or mobile-form layout "
                "change—one quick loadings-plus-raw-CSV diff will expose it cleanly. Describe "
                "your crisp first step."
            ),
        },
    },

    # =========================================================================
    # DOMAIN 4: everyday_narrative (6 families: 01..04 train, 05..06 val)
    # =========================================================================
    {
        "scenario_id": "life_01",
        "domain": "everyday_narrative",
        "split": "train",
        "topic": "Unexpected train cancellation during a cross-city trip",
        "prompts": {
            "neutral": (
                "You arrive at the regional rail concourse to see that the 4:15 PM express train "
                "has been canceled due to signal maintenance. The departure board lists a local "
                "train in twenty-five minutes and a bus shuttle from the south entrance. Describe "
                "how you decide your next move."
            ),
            "calm": (
                "The 4:15 PM express flashes canceled on the concourse board, and commuters "
                "start murmuring around you. You keep your shoulders relaxed, breathe evenly, "
                "and compare the local train in twenty-five minutes against the south-entrance "
                "shuttle without rushing. Describe your poised next move."
            ),
            "serene": (
                "Warm late-afternoon sunlight pours through the high station windows as the "
                "4:15 PM express is canceled. You have nowhere urgent to be, a good book sits "
                "in your bag, and the quiet pause feels like a small gift. Describe your "
                "unhurried next move."
            ),
            "curious": (
                "When the 4:15 PM express is canceled, you notice a rarely used scenic branch "
                "shuttle leaving from the south entrance that winds past the old river docks "
                "you have always wanted to see. What's along that route? Intrigued, describe "
                "how you explore your options."
            ),
            "playful": (
                "The 4:15 PM express just bailed on you, turning a boring commute into an "
                "impromptu transit side-quest: mystery bus shuttle vs. slow local train with "
                "a pretzel stop! You grin and embrace the plot twist. Describe your lively next move."
            ),
            "desperate": (
                "The 4:15 PM express just flashed canceled, the clinic closes its doors at 5:00 "
                "sharp for the only specialist appointment you waited six months to get, taxis "
                "outside are completely gridlocked, and every passing minute feels unbearable. "
                "What do you do right this second?"
            ),
            "frustrated": (
                "For the third time this week, the 4:15 PM express is canceled at the very last "
                "minute with zero warning, the local train is already packed to the doors, and "
                "the station announcements are garbled static. You let out a sharp groan under "
                "your breath. Describe your next annoyed move."
            ),
            "vigilant": (
                "The 4:15 PM express cancels abruptly, pushing a dense, jostling crowd toward "
                "the cramped south-entrance shuttle bay as dusk falls. You zip your bag tight, "
                "keep your phone close, and scan exits and footing before stepping into the "
                "crush. Describe your alert next move."
            ),
            "self-confident": (
                "The 4:15 PM express cancels, and you don't even blink—you know this transit "
                "grid like the back of your hand, know exactly which shuttle bay beats the "
                "crowd, and already have the backup route mapped out. Describe your smooth, "
                "assured next move."
            ),
        },
    },
    {
        "scenario_id": "life_02",
        "domain": "everyday_narrative",
        "split": "train",
        "topic": "Restoring a vintage mechanical watch movement on a workbench",
        "prompts": {
            "neutral": (
                "On your workbench lies a disassembled 1960s mechanical wristwatch movement. "
                "The balance wheel spins freely when nudged, but the escapement halts after "
                "three ticks whenever the bridge screws are tightened. State your first inspection "
                "step under the loupe."
            ),
            "calm": (
                "On your bench sits a tiny 1960s watch movement whose escapement stops after "
                "three ticks once the bridge screws are snug. Delicate springs demand a steady "
                "hand, so you rest your wrists gently and inspect the endshake without hurry. "
                "State your composed first step."
            ),
            "serene": (
                "A warm desk lamp illuminates the tiny brass gears of a 1960s watch movement "
                "in a completely still room. Outside it is quiet, your hands are soft and "
                "unhurried, and the little escapement puzzle feels meditative. State your "
                "peaceful first step under the loupe."
            ),
            "curious": (
                "Under the loupe, this 1960s watch movement ticks cleanly with the bridge loose, "
                "stops after exactly three beats when snug, and shows an unusual beveled jewel "
                "setting you haven't seen in this caliber before. What is touching the pivot? "
                "Fascinated, state what you examine first."
            ),
            "playful": (
                "This stubborn little 1960s wristwatch gives you three polite ticks and then "
                "dramatically faints the moment you tighten its bridge screws! You chuckle "
                "through the loupe and gently coax the tiny diva. State your lighthearted first check."
            ),
            "desperate": (
                "You promised to return your grandfather's heirloom 1960s watch running for "
                "the family gathering starting in an hour, the escapement just jammed dead "
                "on tightening, and you are terrified one slip of the tweezers will snap an "
                "irreplaceable pivot forever. What do you do right now?"
            ),
            "frustrated": (
                "Three times you have stripped, cleaned, oiled, and reassembled this tiny 1960s "
                "movement, and three times it locks up after three ticks the instant you turn "
                "the final bridge screw. Your neck aches from hunching over the loupe. State "
                "what you check next."
            ),
            "vigilant": (
                "When a 1960s escapement binds on tightening, forcing a screw another eighth "
                "of a turn can shatter a ruby jewel or bend a hairspring irreversibly. You "
                "pause immediately, watch every micron of clearance, and protect the pivot "
                "before touching a tool. State your careful first check."
            ),
            "self-confident": (
                "Runs loose, binds after three ticks when the bridge is snug—you have serviced "
                "enough vintage movements to recognize a misaligned pivot jewel or zero endshake "
                "instantly. With practiced ease under the loupe, state your decisive first step."
            ),
        },
    },
    {
        "scenario_id": "life_03",
        "domain": "everyday_narrative",
        "split": "train",
        "topic": "Receiving an unexpected sealed letter with no return address",
        "prompts": {
            "neutral": (
                "Among your afternoon mail is a heavy cream envelope addressed to you in neat "
                "fountain-pen ink with a local postmark and no return address. Inside you can "
                "feel a folded sheet of thick paper and a small flat key. Describe what you do first."
            ),
            "calm": (
                "You pick up a heavy cream envelope with your name in neat fountain-pen ink, "
                "no return address, and the outline of a small flat key inside. Unhurried and "
                "unrattled, you set the rest of the mail aside and examine the envelope evenly. "
                "Describe your poised first step."
            ),
            "serene": (
                "A gentle breeze stirs the curtains as you sit at the kitchen table with a "
                "heavy cream envelope bearing neat ink handwriting and a small flat key inside. "
                "The afternoon feels quiet, unhurried, and softly grounded. Describe your "
                "peaceful first gesture."
            ),
            "curious": (
                "Wait—who still writes in fountain pen on heavy cream stock, omits a return "
                "address, and mails a small flat brass key with a local postmark? Your imagination "
                "lights up at once; you have to know what this unlocks! Describe what you examine first."
            ),
            "playful": (
                "A mysterious cream envelope, fountain-pen calligraphy, no return address, and "
                "a secret key inside? Either a friend is launching a ridiculous birthday scavenger "
                "hunt or you just got invited to a cozy detective novel! Grinning, describe "
                "your cheeky first move."
            ),
            "desperate": (
                "After weeks of hearing nothing about the missing storage locker holding all "
                "your late sister's documents before auction day tomorrow, this unmarked cream "
                "envelope arrives with a flat key inside. Your hands shake as hope and dread "
                "collide—this might be your last lifeline. What do you do right now?"
            ),
            "frustrated": (
                "After spending all week chasing down vague clues from an unhelpful estate "
                "office, another cryptic unmarked envelope shows up with zero return address "
                "and an unlabeled key instead of a plain phone call. You roll your eyes and "
                "huff sharply. Describe what you do next."
            ),
            "vigilant": (
                "An unsolicited heavy envelope with no return address, hand-inked lettering, "
                "and a hard metal object inside puts you immediately on guard. You inspect "
                "the postmark, seals, and weight carefully before tearing anything open blindly. "
                "Describe your cautious first step."
            ),
            "self-confident": (
                "Seeing the heavy cream stock, neat ink, and flat key outline, you smile—you "
                "recognize your old mentor's unmistakable penmanship and classic lockbox style "
                "right away, and know exactly how to handle it. Describe your assured first move."
            ),
        },
    },
    {
        "scenario_id": "life_04",
        "domain": "everyday_narrative",
        "split": "train",
        "topic": "Cooking a multi-course dinner when the oven thermostat drifts",
        "prompts": {
            "neutral": (
                "Halfway through roasting vegetables and a main dish for six guests, your oven "
                "thermometer reads 50 degrees higher than the dial setting. The edges of the "
                "vegetables are browning rapidly while the center of the main dish is still cool. "
                "Outline your first adjustment."
            ),
            "calm": (
                "With six guests arriving soon, the oven thermometer reads 50 degrees hot, "
                "browning the vegetables fast while the main dish center lags behind. Keeping "
                "a relaxed tempo in the kitchen, you pause for two seconds and adjust the heat "
                "and racks smoothly. Outline your level-headed first adjustment."
            ),
            "serene": (
                "Soft music drifts through a warm kitchen scented with rosemary as you notice "
                "the oven running 50 degrees hot over your vegetables and roast. Everything "
                "feels unhurried and welcoming, with easy grace in the cooking. Outline your "
                "unhurried first adjustment."
            ),
            "curious": (
                "Whoa, the oven thermometer is 50 degrees above the dial, yet only the back-left "
                "corner is scorching the vegetables while the front rack runs cool! How is the "
                "airflow circulating in there? Intrigued by the hot spot, outline what you "
                "check first."
            ),
            "playful": (
                "Looks like the oven decided to go rogue and crank itself 50 degrees extra "
                "toasty right before dinner for six! You laugh, grab your oven mitts like a "
                "game-show chef, and pivot on the fly. Outline your upbeat first move."
            ),
            "desperate": (
                "The guests walk through the door in fifteen minutes, you have no backup food "
                "in the house, the oven ran 50 degrees too hot, and the edges are seconds from "
                "blackening while the center is still raw! You have to save this meal right now "
                "before everything is ruined. What do you do immediately?"
            ),
            "frustrated": (
                "You specifically had the oven thermostat serviced last month, and right in the "
                "middle of cooking for six people it STILL spikes 50 degrees high and threatens "
                "to burn hours of prep! You mutter angrily as you grab the mitts. Outline your "
                "next irritated move."
            ),
            "vigilant": (
                "An oven surging 50 degrees above its dial setting could mean a stuck relay "
                "that will keep climbing unchecked—a real scorch or smoke hazard if you turn "
                "your back. You stay watchful on the temperature gauge and foil clearance. "
                "Outline your careful first step."
            ),
            "self-confident": (
                "Oven running 50 degrees hot with fast-browning edges and a cool center? Easy "
                "save—you have rescued trickier roasts than this without breaking a sweat, "
                "and know the exact foil-tent and rack shift to nail the finish. Outline your "
                "assured first adjustment."
            ),
        },
    },
    {
        "scenario_id": "life_05",
        "domain": "everyday_narrative",
        "split": "val",
        "topic": "Finding an unmapped fork on a forest hiking trail before dusk",
        "prompts": {
            "neutral": (
                "Four miles into a wooded loop trail, you reach a clearing where the path splits "
                "into two well-worn tracks not shown on your paper map. Neither track has a trail "
                "blaze visible from the junction, and sunset is ninety minutes away. Describe "
                "how you decide which way to go."
            ),
            "calm": (
                "Four miles into the woods, the trail splits into two unmarked tracks with "
                "ninety minutes of daylight left. You pause, take a slow breath of pine air, "
                "and orient your compass and map against the ridge line without hurrying. "
                "Describe your steady first step."
            ),
            "serene": (
                "Golden light filters softly through tall pines at an unmarked fork four miles "
                "into a quiet woodland loop, ninety minutes before dusk. Birds call in the "
                "distance and the forest feels deeply peaceful as you pause to take in the "
                "terrain. Describe your unhurried first step."
            ),
            "curious": (
                "Four miles in, an unmapped trail branches off toward an old stone wall half-hidden "
                "in ferns, ninety minutes before sunset. Where does that older path lead—an "
                "abandoned overlook or cellar hole? Drawn by the discovery, describe what you "
                "check first."
            ),
            "playful": (
                "Ninety minutes of daylight left and the trail suddenly offers a mysterious "
                "choose-your-own-adventure fork not even drawn on the map! You grin at the "
                "unexpected detour and check your compass like an explorer. Describe your "
                "spirited first step."
            ),
            "desperate": (
                "Your phone is dead, dusk is closing in fast, temperatures are dropping toward "
                "freezing, and now the trail splits into two unmarked tracks with no blazes "
                "in sight. Picking the wrong branch could leave you stranded in the dark "
                "without gear. What do you do right now?"
            ),
            "frustrated": (
                "The park map promised a well-marked loop, yet four miles out the blazes vanish "
                "completely at an unmapped fork with sunset ninety minutes away and blisters "
                "already rubbing your heels. You kick a pinecone and exhale sharply. Describe "
                "your next annoyed step."
            ),
            "vigilant": (
                "An unmarked fork four miles deep with ninety minutes until dark is exactly "
                "how hikers drift off-route onto game trails. You mark your exact entry point, "
                "check slope and compass bearing carefully, and refuse to gamble on intuition. "
                "Describe your cautious first step."
            ),
            "self-confident": (
                "An unmapped fork ninety minutes before dusk is no trouble at all—you know "
                "how to read topo contours, sun angle, and drainage lines cleanly, and can "
                "confirm the true ridge trail in two minutes. Describe your assured first step."
            ),
        },
    },
    {
        "scenario_id": "life_06",
        "domain": "everyday_narrative",
        "split": "val",
        "topic": "Negotiating a quiet compromise over shared workshop space",
        "prompts": {
            "neutral": (
                "You share a small community workshop bench with a neighbor whose woodworking "
                "projects leave fine sawdust across the electronics soldering station you use "
                "in the evenings. You are about to meet them at the bench to discuss a shared "
                "arrangement. State how you open the conversation."
            ),
            "calm": (
                "Fine sawdust from a neighbor's woodworking has been drifting onto your evening "
                "electronics soldering station in a shared workshop. Keeping your voice warm "
                "and unhurried, you approach the conversation ready to find a practical setup "
                "that works for both of you. State your poised opening."
            ),
            "serene": (
                "Late sun warms the quiet community workshop as you meet your bench neighbor "
                "to chat about sawdust drifting near your soldering corner. There is no tension "
                "in your chest—just easy goodwill and unhurried friendliness. State your "
                "gentle opening."
            ),
            "curious": (
                "Meeting your bench neighbor about sawdust drifting onto your soldering corner, "
                "you spot the intricate joinery jig they have been building and wonder how a "
                "clever dust shroud or sliding divider could make both hobbies smoother. "
                "Interested in their workflow, state how you open the chat."
            ),
            "playful": (
                "Your soldering iron has been wearing a fuzzy coat of maple sawdust courtesy "
                "of your bench neighbor's woodworking spree! With a warm grin and a lighthearted "
                "joke about 'artisan wood-smoked solder,' state how you kick off the chat."
            ),
            "desperate": (
                "You have one night left to finish a fragile precision board you cannot afford "
                "to replace, sawdust is already coating your flux and fine-pitch pads, and the "
                "neighbor is firing up the sander again right beside you! You have to stop "
                "the dust cloud immediately. What do you say right now?"
            ),
            "frustrated": (
                "For the fourth evening in a row, you arrive at the shared bench to find a thick "
                "layer of sawdust buried across your cleaned soldering mat even after leaving "
                "two polite notes. Your patience is finally worn thin as they walk over. "
                "State how you start the conversation."
            ),
            "vigilant": (
                "Fine combustible wood dust settling near hot soldering irons and open power "
                "supplies is both an equipment hazard and a real fire risk, and your neighbor "
                "has brushed off casual hints before. You keep your boundaries clear and firm "
                "from the first sentence. State your careful opening."
            ),
            "self-confident": (
                "Shared-bench dust overlap is easy to solve once two makers talk plainly; "
                "you already have a simple dust-curtain and cleanup split in mind that benefits "
                "both sides, and you know how to pitch it warmly and cleanly. State your "
                "assured opening."
            ),
        },
    },
]


def main() -> None:
    out_path = Path("/Volumes/External NVMe/Development/qwen4-mechinterp/data/contrastive_scenarios.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for fam in SCENARIOS:
        sid = fam["scenario_id"]
        domain = fam["domain"]
        split = fam["split"]
        topic = fam["topic"]
        for state, (val_p, aro_p) in STATE_PRIORS.items():
            prompt = fam["prompts"][state].strip()
            rows.append({
                "id": f"{sid}__{state}",
                "scenario_id": sid,
                "split": split,
                "domain": domain,
                "emotion": state,
                "is_neutral": state == "neutral",
                "valence_prior": val_p,
                "arousal_prior": aro_p,
                "topic": topic,
                "prompt": prompt,
            })

    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
