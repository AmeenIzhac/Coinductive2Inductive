#!/usr/bin/env python3
"""Protocol types and parsing functions for MPST (Multiparty Session Types)."""
import re
from enum import Enum


# ─────────────────────────────────────────────────────────────────────────────
# Action Enum
# ─────────────────────────────────────────────────────────────────────────────
class Action(Enum):
    """Action type for local session types."""
    Sending = "Sending"
    Receiving = "Receiving"


# ─────────────────────────────────────────────────────────────────────────────
# Global Types
# ─────────────────────────────────────────────────────────────────────────────
class GEnd:
    """Global type representing protocol termination."""
    def __init__(self):
        pass

    def roles(self):
        return set()
    
    def size(self):
        return 0

    def __str__(self):
        return ""
    
    def _to_scribble_body(self, indent=0):
        return ""
    
    def to_compact_string(self):
        return "GEnd"


class GRec:
    """Global type representing recursion."""
    def __init__(self, label, cont):
        self.label = label
        self.cont = cont
    
    def roles(self):
        return self.cont.roles()

    def size(self):
        return self.cont.size()

    def _to_scribble_body(self, indent=0):
        return f"{'  ' * indent}rec {self.label} {{\n" + self.cont._to_scribble_body(indent + 1) + f"{'  ' * indent}}}\n"

    def to_string(self, indent=0):
        if indent == 0:
            roles = sorted(self.roles())
            roles_str = ", ".join([f"role {r}" for r in roles])
            body = self._to_scribble_body(indent + 1)
            return f"global protocol example({roles_str}) {{\n" + body + "}\n"
        return self._to_scribble_body(indent)

    def __str__(self):
        return self.to_string()
    
    def to_compact_string(self):
        return f"Rec {self.label} ( {self.cont.to_compact_string()} )"


class GVar:
    """Global type representing a recursion variable."""
    def __init__(self, label):
        self.label = label
    
    def roles(self):
        return set()
    
    def size(self):
        return 0
    
    def _to_scribble_body(self, indent=0):
        return f"{'  ' * indent}continue {self.label};\n"
    
    def to_compact_string(self):
        return f"continue {self.label}"


class GComm:
    """Global type representing a communication with choices."""
    def __init__(self, sender, receiver, choices):
        self.sender = sender
        self.receiver = receiver
        self.choices = choices

    def roles(self):
        if not self:
            return set()
        rs = set()
        rs.add(self.sender)
        rs.add(self.receiver)
        for cont in self.conts():
            if cont:
                rs.update(cont.roles())
                
        return rs

    def labels(self):
        return list(self.choices.keys())

    def conts(self):
        return list(self.choices.values())

    def size(self):
        size = 0
        for _, cont in self.choices.items():
            size += 1
            if cont:
                size += cont.size()
        return size

    def __str__(self):
        return self.to_string()

    def to_string(self, indent=0):
        if indent == 0:
            roles = sorted(self.roles())
            roles_str = ", ".join([f"role {r}" for r in roles])
            body = self._to_scribble_body(indent + 1)
            return f"global protocol example({roles_str}) {{\n" + body + "}\n"

        return self._to_scribble_body(indent)

    def _to_scribble_body(self, indent=0):
        if isinstance(self, GRec):
            return f"{'  ' * indent}rec {self.label} {{\n" + self.cont._to_scribble_body(indent) + f"{'  ' * indent}}}\n"
        if isinstance(self, GVar):
            return f"{'  ' * indent}continue {self.label};\n"
        if len(self.choices) == 1:
            (label, cont), = self.choices.items()
            base_msg = f"{'  ' * indent}{label} from {self.sender} to {self.receiver};\n"
            if cont:
                return base_msg + cont._to_scribble_body(indent)
            else:
                return base_msg
        else:
            choice_header = f"{'  ' * indent}choice at {self.sender} {{\n"
            choice_items = []
            for key, value in self.choices.items():
                item = f"{'  ' * (indent+1)}{key} from {self.sender} to {self.receiver};\n"
                if value:
                    item += value._to_scribble_body(indent=indent+1)
                choice_items.append(item)
            return choice_header + f"{'  ' * indent}}} or {{\n".join(choice_items) + f"{'  ' * indent}}}\n"

    def to_haskell_type_string(self):
        if isinstance(self, GRec):
            return f"GRec {self.label} ( {self.cont.to_haskell_type_string()} )" if self.cont else f"GRec {self.label} GEnd"
        if isinstance(self, GVar):
            return f"GVar {self.label}"
        return f"GComm {self.sender} {self.receiver} [ " + " , ".join(
        [
            f"Choice {label} ( {cont.to_string()} )" if cont else f"Choice {label} GEnd"
            for label, cont in self.choices.items()
        ]
    ) + " ]"

    def to_compact_string(self):
        choices_str = " , ".join([
            f"Choice {label} ( {cont.to_compact_string()} )"
            for label, cont in self.choices.items()
        ])
        return f"GComm {self.sender} {self.receiver} [ {choices_str} ]"


# ─────────────────────────────────────────────────────────────────────────────
# Local (Session) Types
# ─────────────────────────────────────────────────────────────────────────────
class SEnd:
    """Local type representing session end."""
    def __init__(self):
        pass

    def roles(self):
        return set()

    def to_string(self, indent=0):
        return ""

    def __str__(self):
        return ""


class SRec:
    """Local type representing recursion."""
    def __init__(self, label, cont):
        self.label = label
        self.cont = cont

    def roles(self):
        return self.cont.roles()

    def size(self):
        return self.cont.size()

    def to_string(self, indent=0):
        return f"{'  ' * indent}rec {self.label} {{\n" + self.cont.to_string(indent) + f"{'  ' * indent}}}\n"


class SVar:
    """Local type representing a recursion variable."""
    def __init__(self, label):
        self.label = label
    
    def roles(self):
        return set()


class SComm:
    """Local type representing a communication with choices."""
    def __init__(self, role, action, other, choices):
        self.role = role
        self.action = action
        self.other = other
        self.choices = choices

    def __str__(self):
        roles = set()
        self.roles()
        roles = list(roles)
        result = self.to_string()
        return result

    def roles(self):
        if not self:
            return set()
        if isinstance(self, SRec):
            return self.cont.roles()
        if isinstance(self, SVar):
            return set()
        rs = set()
        rs.add(self.other)
        for cont in self.conts():
            if cont:
                rs.update(cont.roles())
                
        return rs

    def labels(self):
        return list(self.choices.keys())

    def conts(self):
        return list(self.choices.values())

    def to_string(self, indent=0):
        if isinstance(self, SRec):
            return f"{'  ' * indent}rec {self.label} {{\n" + self.cont.to_string(indent) + f"{'  ' * indent}}}\n"
        if isinstance(self, SVar):
            return f"{'  ' * indent}continue {self.label};\n"
        if len(self.choices) == 1:
            (label, cont), = self.choices.items()
            direction = "from" if self.action == Action.Receiving else "to"
            base_msg = f"{'  ' * indent}{label} {direction} {self.other};\n"
            if cont:
                return base_msg + cont.to_string(indent)
            else:
                return base_msg
        else:
            chooser = self.role if self.action == Action.Sending else self.other
            choice_header = f"{'  ' * indent}choice at {chooser} {{\n"
            choice_items = []
            for key, value in self.choices.items():
                direction = "from" if self.action == Action.Receiving else "to"
                item = f"{'  ' * (indent+1)}{key} {direction} {self.other};\n"
                if value:
                    item += value.to_string(indent=indent+1)
                choice_items.append(item)
            return choice_header + f"{'  ' * indent}}} or {{\n".join(choice_items) + f"{'  ' * indent}}}\n"

    def to_haskell_type_string(self):
        if isinstance(self, SRec):
            return f"SRec {self.label} ( {self.cont.to_haskell_type_string()} )" if self.cont else f"SRec {self.label} SEnd"
        if isinstance(self, SVar):
            return f"SVar {self.label}"
        prefix = "SRecv" if self.action == Action.Receiving else "SSend"
        return prefix + f" {self.other} [ " + " , ".join(
            [
                f"Choice {label} ( {cont.to_haskell_type_string()} )" if cont else f"Choice {label} SEnd"
                for label, cont in self.choices.items()
            ]
        ) + " ]"


# ─────────────────────────────────────────────────────────────────────────────
# Projection Functions
# ─────────────────────────────────────────────────────────────────────────────
def project(t, role):
    """Project a global type onto a role to get a local type."""
    if not t:
        return None
    if isinstance(t, GEnd):
        return SEnd()
    if isinstance(t, GRec):
        return SRec(t.label, project(t.cont, role))
    if isinstance(t, GVar):
        return SVar(t.label)
    if not t.choices:
        raise Exception("project: failed to project, t has no choices")
    if role == t.sender:
        return SComm(role, Action.Sending, t.receiver, { l : project(c, role) for l, c in t.choices.items() })
    elif role == t.receiver:
        return SComm(role, Action.Receiving, t.sender, { l : project(c, role) for l, c in t.choices.items() })
    else:
        return merge([ project(c, role) for c in t.conts() ], role, t)


def merge(ts, role, dw):
    """Merge a list of local types."""
    if len(ts) == 0:
        raise Exception("merge: expecting at least one local type")

    if len(ts) == 1:
        return ts[0]
    
    result = merge_pair(ts[0], ts[1], role, dw)

    for t in ts[2:]:
        result = merge_pair(result, t, role, dw)

    return result


def merge_pair(t1, t2, role, dw):
    """Merge two local types."""
    if not t1 and not t2:
        return None
    
    if not t1 or not t2:
        raise Exception("merge_pair: failed to merge one is None (end), the other is not")

    if isinstance(t1, SEnd) and isinstance(t2, SEnd):
        return SEnd()

    if isinstance(t1, SRec) and isinstance(t2, SRec): # and t1.label == t2.label:
        return SRec(t1.label, merge_pair(t1.cont, t2.cont, role, dw))
    
    if isinstance(t1, SVar) and isinstance(t2, SVar): # and t1.label == t2.label:
        return SVar(t1.label)

    if isinstance(t1, SRec) or isinstance(t2, SRec) or isinstance(t1, SVar) or isinstance(t2, SVar):
        raise Exception(f"merge_pair: failed to merge one is {type(t1)} or {type(t2)}, the other is not")

    if isinstance(t1, SComm) and isinstance(t2, SComm) and t1.action == t2.action and t1.other == t2.other and len(t1.labels()) == len(t2.labels()) == 1:
        return SComm(role, t1.action, t1.other, { t1.labels()[0] : merge_pair(t1.conts()[0], t2.conts()[0], role, dw) })

    if isinstance(t1, SComm) and isinstance(t2, SComm) and t1.action == Action.Sending and t2.action == Action.Sending and t1.other == t2.other and set(t1.labels()) == set(t2.labels()):
        return SComm(role, Action.Sending, t1.other, { l : merge_pair(t1.choices[l], t2.choices[l], role, dw) for l in t1.labels() })
    
    if isinstance(t1, SComm) and isinstance(t2, SComm) and t1.action == Action.Receiving and t2.action == Action.Receiving and t1.other == t2.other:
        shared_labels = [ l for l in t1.labels() if l in t2.labels() ]
        t1_only = [ l for l in t1.labels() if l not in t2.labels() ]
        t2_only = [ l for l in t2.labels() if l not in t1.labels() ]
        merged = { l : merge_pair(t1.choices[l], t2.choices[l], role, dw) for l in shared_labels }
        merged.update({ l : t1.choices[l] for l in t1_only })
        merged.update({ l : t2.choices[l] for l in t2_only })
        return SComm(role, Action.Receiving, t1.other, merged)

    raise Exception(f"merge failed over here on {role} \n {dw}")


# ─────────────────────────────────────────────────────────────────────────────
# Compact String Parsing
# ─────────────────────────────────────────────────────────────────────────────
def parse_compact_string(s):
    """
    Parse a compact string representation back into GComm/GRec/GVar/GEnd objects.
    
    Examples:
    - "GEnd" -> GEnd()
    - "continue t1" -> GVar("t1")
    - "GComm A B [ Choice m1 ( GEnd ) ]" -> GComm("A", "B", {"m1": GEnd()})
    - "Rec t1 ( GComm A B [ Choice m1 ( continue t1 ) ] )" -> GRec("t1", GComm(...))
    """
    s = s.strip()
    
    if s == "GEnd":
        return GEnd()
    
    if s.startswith("continue "):
        label = s[9:].strip()
        return GVar(label)
    
    if s.startswith("Rec "):
        # Format: Rec <label> ( <content> )
        rest = s[4:].strip()
        # Find the label (next word)
        space_idx = rest.find(" ")
        label = rest[:space_idx]
        rest = rest[space_idx:].strip()
        # Rest should be ( <content> )
        if rest.startswith("(") and rest.endswith(")"):
            content = rest[1:-1].strip()
            return GRec(label, parse_compact_string(content))
        else:
            raise ValueError(f"Invalid Rec format: {s}")
    
    if s.startswith("GComm "):
        # Format: GComm <sender> <receiver> [ <choices> ]
        rest = s[6:].strip()
        parts = rest.split(" ", 2)
        sender = parts[0]
        receiver = parts[1]
        rest = parts[2].strip()
        
        # Rest should be [ <choices> ]
        if rest.startswith("[") and rest.endswith("]"):
            choices_str = rest[1:-1].strip()
            choices = parse_choices(choices_str)
            return GComm(sender, receiver, choices)
        else:
            raise ValueError(f"Invalid GComm format: {s}")
    
    raise ValueError(f"Unknown format: {s}")


def parse_choices(s):
    """
    Parse the choices part: "Choice m1 ( <content> ) , Choice m2 ( <content> )"
    Returns a dict { label: parsed_content }
    """
    choices = {}
    s = s.strip()
    
    while s:
        if not s.startswith("Choice "):
            break
        
        rest = s[7:].strip()
        # Find the label (next word before space or open paren)
        label_end = rest.find(" ")
        label = rest[:label_end]
        rest = rest[label_end:].strip()
        
        # Now find the matching parentheses for the content
        if not rest.startswith("("):
            raise ValueError(f"Expected '(' after label: {s}")
        
        # Find matching closing paren
        paren_depth = 0
        bracket_depth = 0
        content_end = -1
        for i, c in enumerate(rest):
            if c == "(":
                paren_depth += 1
            elif c == ")":
                paren_depth -= 1
                if paren_depth == 0:
                    content_end = i
                    break
            elif c == "[":
                bracket_depth += 1
            elif c == "]":
                bracket_depth -= 1
        
        if content_end == -1:
            raise ValueError(f"Unmatched parentheses: {s}")
        
        content = rest[1:content_end].strip()
        choices[label] = parse_compact_string(content)
        
        # Move past this choice
        rest = rest[content_end + 1:].strip()
        
        # Skip the comma separator if present
        if rest.startswith(","):
            s = rest[1:].strip()
        else:
            s = rest
    
    return choices


# ─────────────────────────────────────────────────────────────────────────────
# Scribble Format Conversion
# ─────────────────────────────────────────────────────────────────────────────
def compact_to_scribble(compact_str, protocol_name="example"):
    """
    Convert a compact string representation to Scribble protocol syntax.
    
    Args:
        compact_str: The compact string like "GComm A B [ Choice m1 ( GEnd ) ]"
        protocol_name: The name to use for the protocol (default: "example")
    
    Returns:
        A string in Scribble format like:
        global protocol example(role A, role B) {
            m1 from A to B;
        }
    """
    parsed = parse_compact_string(compact_str)
    
    if isinstance(parsed, GEnd):
        return f"global protocol {protocol_name}() {{\n}}\n"
    
    roles = sorted(parsed.roles())
    roles_str = ", ".join([f"role {r}" for r in roles])
    body = parsed._to_scribble_body(indent=1)
    
    return f"global protocol {protocol_name}({roles_str}) {{\n{body}}}\n"


def parse_scribble_protocol(scribble_str):
    """
    Parse a Scribble protocol string into GComm/GRec/GVar/GEnd objects.
    
    Args:
        scribble_str: The scribble format string like:
            global protocol example(role A, role B) {
                m1 from A to B;
            }
    
    Returns:
        A GComm/GRec/GVar/GEnd object representing the protocol.
    """
    # Remove comments and normalize whitespace
    lines = scribble_str.strip().split('\n')
    lines = [l.split('//')[0].strip() for l in lines]  # Remove line comments
    content = ' '.join(lines)
    
    # Extract the body between the outermost braces
    match = re.search(r'global\s+protocol\s+\w+\s*\([^)]*\)\s*\{(.*)\}\s*$', content, re.DOTALL)
    if not match:
        raise ValueError(f"Invalid Scribble protocol format: {scribble_str[:100]}...")
    
    body = match.group(1).strip()
    
    if not body:
        return GEnd()
    
    return parse_scribble_body(body)


def parse_scribble_body(body):
    """
    Parse the body of a Scribble protocol (the content inside braces).
    Returns a GComm/GRec/GVar/GEnd object.
    """
    body = body.strip()
    
    if not body:
        return GEnd()
    
    # Check for 'rec' block
    rec_match = re.match(r'rec\s+(\w+)\s*\{(.*)$', body, re.DOTALL)
    if rec_match:
        label = rec_match.group(1)
        rest = rec_match.group(2)
        # Find matching closing brace
        brace_depth = 1
        end_idx = 0
        for i, c in enumerate(rest):
            if c == '{':
                brace_depth += 1
            elif c == '}':
                brace_depth -= 1
                if brace_depth == 0:
                    end_idx = i
                    break
        rec_body = rest[:end_idx].strip()
        after_rec = rest[end_idx + 1:].strip()
        
        rec_content = parse_scribble_body(rec_body)
        
        # If there's content after the rec block, we need to sequence them
        if after_rec:
            raise ValueError(f"Unexpected content after rec block: {after_rec}")
        
        return GRec(label, rec_content)
    
    # Check for 'continue' statement
    continue_match = re.match(r'continue\s+(\w+)\s*;(.*)$', body, re.DOTALL)
    if continue_match:
        label = continue_match.group(1)
        after = continue_match.group(2).strip()
        if after:
            raise ValueError(f"Unexpected content after continue: {after}")
        return GVar(label)
    
    # Check for 'choice' block
    choice_match = re.match(r'choice\s+at\s+(\w+)\s*\{(.*)$', body, re.DOTALL)
    if choice_match:
        chooser = choice_match.group(1)
        rest = choice_match.group(2)
        
        # Parse choice branches
        branches = []
        current_branch = ""
        brace_depth = 1
        i = 0
        
        while i < len(rest):
            c = rest[i]
            if c == '{':
                brace_depth += 1
                current_branch += c
            elif c == '}':
                brace_depth -= 1
                if brace_depth == 0:
                    # End of choice block
                    branches.append(current_branch.strip())
                    break
                else:
                    current_branch += c
            elif rest[i:i+5] == '} or {' and brace_depth == 1:
                # Branch separator
                branches.append(current_branch.strip())
                current_branch = ""
                i += 5
                continue
            else:
                current_branch += c
            i += 1
        
        if not branches:
            raise ValueError(f"No branches found in choice block")
        
        # Parse each branch to extract the first message and build GComm
        choices = {}
        sender = None
        receiver = None
        
        for branch_body in branches:
            # Each branch should start with a message
            msg_match = re.match(r'(\w+)\s+from\s+(\w+)\s+to\s+(\w+)\s*;(.*)$', branch_body, re.DOTALL)
            if not msg_match:
                raise ValueError(f"Expected message at start of choice branch: {branch_body[:50]}")
            
            label = msg_match.group(1)
            branch_sender = msg_match.group(2)
            branch_receiver = msg_match.group(3)
            continuation = msg_match.group(4).strip()
            
            if sender is None:
                sender = branch_sender
                receiver = branch_receiver
            elif sender != branch_sender or receiver != branch_receiver:
                raise ValueError(f"Inconsistent sender/receiver in choice branches")
            
            cont = parse_scribble_body(continuation) if continuation else GEnd()
            choices[label] = cont
        
        return GComm(sender, receiver, choices)
    
    # Check for simple message
    msg_match = re.match(r'(\w+)\s+from\s+(\w+)\s+to\s+(\w+)\s*;(.*)$', body, re.DOTALL)
    if msg_match:
        label = msg_match.group(1)
        sender = msg_match.group(2)
        receiver = msg_match.group(3)
        continuation = msg_match.group(4).strip()
        
        cont = parse_scribble_body(continuation) if continuation else GEnd()
        return GComm(sender, receiver, {label: cont})
    
    raise ValueError(f"Cannot parse Scribble body: {body[:100]}...")


def scribble_to_compact(scribble_str):
    """
    Convert a Scribble protocol string to compact string format.
    
    Args:
        scribble_str: The scribble format string
    
    Returns:
        A compact string like "GComm A B [ Choice m1 ( GEnd ) ]"
    """
    parsed = parse_scribble_protocol(scribble_str)
    return parsed.to_compact_string()
