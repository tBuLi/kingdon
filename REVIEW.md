# Reviewing kingdon

A review of kingdon judges structure at least as much as correctness. A change that passes every test but makes a module shallower, adds coupling or grows the math API is a change with important findings. Apply every check below to the diff and to the code it connects to, and report each finding under the first heading it fits.

## Vocabulary

- **Module**: anything with an interface and an implementation, from a function to a file.
- **Interface**: everything a caller must know to use a module: names, signatures, invariants, the order calls must happen in.
- **Depth**: how much implementation hides behind how little interface. A deep module gives a lot for a little; a shallow one makes callers know nearly as much as it does.
- **Seam**: a place where behaviour can be changed without editing the code around it, such as an injection hook.
- **Leverage**: how many callers benefit from one module.
- **Locality**: whether one change in meaning is one edit in one place.

Name the term a structural finding is about: "shallow module", "interface leaks X", "new coupling between A and B", "changing X now touches N modules".

## 1. Structure

**Depth.** Flag a new or changed module whose interface is about as complex as its implementation: pass-through functions, wrappers that rename, a class that only holds what its caller already had, a parameter that exists to switch between two behaviours. Flag the opposite too: internal code kept shallow, or twisted around, to spare a private caller.

**Coupling.** Flag each of these:
- a module using another module's private names or private state (`_foo` across files, including writing to another object's `_dict`), unless that name is a deliberate internal interface: a small `_method` its owner offers other kingdon modules, documented as such, so the knowledge behind it stays in one place;
- a new import edge between kingdon modules; show the edge and ask whether the change justifies it;
- a test importing or asserting on private names;
- one piece of knowledge, such as a list of operator names or a dispatch on types, now living in two places.

**Math API.** The math API is sacred (see `AGENTS.md`). Flag every change to it as breaking. Flag every addition to it, including a new injection hook, unless the change shows why the existing math API cannot express the need. Changes to anything else are free and need no deprecation.

**Coefficient type agnostic.** Flag an `isinstance` check or dispatch on a coefficient type, a new import of a coefficient or array library, and a branch taken for one coefficient type only. The fix is always an existing injection hook or a new general one.

**ADRs.** Flag a change that contradicts an ADR in `docs/adr/` without updating it, and a hard-to-reverse design decision made without one.

## 2. Correctness

Bugs: wrong results, crashes, broken edge cases, mismatches between docstring and behaviour.

## 3. Tests

Flag tests that pin private details, defaults or behaviour a spec leaves open, and more than one test for the same public behaviour. Flag public behaviour the change adds or alters without a test.

Leave out style nits, except where they break a rule in `AGENTS.md`.
