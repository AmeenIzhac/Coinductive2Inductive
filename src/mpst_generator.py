#!/usr/bin/env python3
"""MPST (Multiparty Session Types) generation logic for creating training data."""
import copy
import random
import numpy as np

from .protocol import (
    Action,
    GEnd,
    GRec,
    GVar,
    GComm,
    SEnd,
    SRec,
    SVar,
    SComm,
    project,
)


# ─────────────────────────────────────────────────────────────────────────────
# Counter Classes for Label and Type Variable Generation
# ─────────────────────────────────────────────────────────────────────────────
class Label:
    """Counter for generating unique message labels (m1, m2, ...)."""
    _counter = 0

    @staticmethod
    def next():
        Label._counter += 1
        return f"m{Label._counter}"
    
    @staticmethod
    def reset():
        Label._counter = 0


class TypeVar:
    """Counter for generating unique type variables (t1, t2, ...)."""
    _counter = 0

    @staticmethod
    def next():
        TypeVar._counter += 1
        return f"t{TypeVar._counter}"
    
    @staticmethod
    def reset():
        TypeVar._counter = 0


# ─────────────────────────────────────────────────────────────────────────────
# Probability Functions and Constants
# ─────────────────────────────────────────────────────────────────────────────
def prob(p):
    """Returns True with probability p (0 to 1)."""
    return np.random.random() < p


P_STOP_BRANCH = 3/4  # probability of stopping when adding branches to a choice
P_UNCONSTRAINED_MSG = 1/5  # probability of introducing a msg between unconstrained roles
P_NEW_REC = lambda depth: 2 / (depth + 2)  # probability of adding a rec (decreases with depth)
P_NEW_MSG = lambda depth: 1 / max((depth * 2) - 2, 1)  # probability of adding a new msg when only GEnd constraints exist


# ─────────────────────────────────────────────────────────────────────────────
# MPST Generation Functions
# ─────────────────────────────────────────────────────────────────────────────
def genitcallerdud():
    """Generate a random projectable MPST protocol."""
    roles = [ "A", "B", "C", "D", "E", "F", "G" ]
    constraints = { r : None for r in roles }

    TypeVar.reset()
    Label.reset()

    return genit(constraints, need_to_add_var=None, depth=0)


# all roles start as None in constraints meaning they can do whatever they want to start with. 
# eventually some will get projected to GEnd and be rekt. 
# then occasionally get set back to None when receiving new labels so they vibing out.
def genit(constraints, need_to_add_var=None, depth=0):
    """
    Generate a global type that satisfies the given constraints.
    
    This is the core MPST generation algorithm. It uses constraint-based generation
    to ensure the resulting protocol is projectable for all roles.
    """
    
    # before i tried first choosing sends, then choosing recieves. 
    # that didnt work cus some SComms werent ready to be inserted cus their other role was expecting to interact w someone else first.
    # this now fixes it cus i make the selection open to both sends and receives, and it allows an SComm to be chosen strictly on the basis its ready to be inserted
    # by checking the other role is also waiting to interact with this role or is None then we know its ok to choose it
    if len([ r for r, c in constraints.items() if not c ]) >= 2 and prob(P_UNCONSTRAINED_MSG):
        eligible_roles = [ r for r, c in constraints.items() if not c ]
        p, q = np.random.choice(eligible_roles, 2, replace = False)
        gcomm = GComm(p, q, { })

        for i in range(10):
            if prob(P_STOP_BRANCH) and len(gcomm.choices) > 0:
                break

            tc = { r : project(next(iter(gcomm.choices.values())), r) for r in constraints.keys() } if gcomm.choices else copy.deepcopy(constraints)
            gcomm.choices[Label.next()] = genit(tc, need_to_add_var = need_to_add_var if i == 0 else None, depth = depth + 1)

        return gcomm

    if any(isinstance(c, SComm) and (not constraints[c.other] or getattr(constraints[c.other], 'other', None) == r) for r, c in constraints.items()):
        # we could allow introducing new msgs for roles with constraint None here with some probability (add later if get this working)


        eligible_comms = [ (c.role, c.other, c.action) for c in constraints.values() if isinstance(c, SComm) and (not constraints[c.other] or getattr(constraints[c.other], 'other', None) == c.role) ]
        p, q, action = random.choice(eligible_comms)

        if action == Action.Receiving and isinstance(constraints[q], SComm) and constraints[q].action == Action.Sending:
            
            gcomm = GComm(q, p, { })
            
            for i, l in enumerate(constraints[q].choices):

                tc = copy.deepcopy(constraints)
                tc[q] = tc[q].choices[l]
                tc[p] = tc[p].choices[l]
                gcomm.choices[l] = genit(tc, need_to_add_var = need_to_add_var if i == 0 else None, depth = depth + 1)
            
            return gcomm

        if action == Action.Sending:

            gcomm = GComm(p, q, { })
            
            for i, l in enumerate(constraints[p].choices):

                tc = copy.deepcopy(constraints)
                tc[p] = tc[p].choices[l]
                tc[q] = tc[q].choices[l] if tc[q] else None
                gcomm.choices[l] = genit(tc, need_to_add_var = need_to_add_var if i == 0 else None, depth = depth + 1)
            
            return gcomm
        
        if action == Action.Receiving: # and therefore we can assume the other is none otherwise we would have fallen into the above case

            gcomm = GComm(q, p, { })
            
            for i, l in enumerate(constraints[p].choices):

                tc = copy.deepcopy(constraints)
                tc[p] = tc[p].choices[l]
                # it could be possible that a receiver has constraint for some labels but the sender acc is only required to send a subset of those labels.
                # cus before i thought if tc[q] is not None, then its cus its the Action.Sending mirror of tc[p]s Action.Receiving constraint.
                # but just like how we can have a receiving constraint with no sender on the other end
                # we can also have a receiving constraint with subset sender on the other end.
                # which is why even after checking tc[q] is not None, we also need to check its got label l as it may only have a subset of the labels p does.
                # oh k so if the other is a send, we cant go and allow it to send all the labels the receive wants cus its acc restricted
                # tc[q] = tc[q].choices[l] if tc[q] and l in tc[q].choices else None 
                gcomm.choices[l] = genit(tc, need_to_add_var = need_to_add_var if i == 0 else None, depth = depth + 1)

            # this is important cus were currently making a communication in fulfilment of the receivers constraint
            # but its important to check if the sender is just fulfilling as a free role in which case they can send new labels
            # or if they too have a send constraint in which case they cant fall into this case as must send exactly as constrained
            if not constraints[q]: 
                
                for i in range(8):

                    if prob(P_STOP_BRANCH) and len(gcomm.choices) > 0:
                        break

                    tc = { r : project(next(iter(gcomm.choices.values())), r) for r in constraints.keys() } if len(gcomm.choices) > 0 else copy.deepcopy(constraints)
                    gcomm.choices[Label.next()] = genit(tc, need_to_add_var = need_to_add_var if i == 0 else None, depth = depth + 1)
            
            return gcomm  

    if any(isinstance(c, SRec) for c in constraints.values()):

        tc = copy.deepcopy(constraints)
        tc = { r : c.cont if isinstance(c, SRec) else c for r, c in tc.items() }
        typevar = TypeVar.next()
        return GRec(typevar, genit(tc, need_to_add_var = typevar, depth = depth + 1)) 

    if any(isinstance(c, SVar) for c in constraints.values()):

        recvars = [ c.label for c in constraints.values() if isinstance(c, SVar) ]
        return GVar(recvars[0])

    # condition for when no constraints other than GEnd (so just exclude those roles) but enough roles free to do sth, in which case we introduce a GRec with a given probability
    if all(not c or isinstance(c, GEnd) for c in constraints.values()) and len([ c for c in constraints.values() if not c ]) > 1 and not need_to_add_var and prob(P_NEW_REC(depth)):

        typevar = TypeVar.next()
        tc = copy.deepcopy(constraints)
        return GRec(typevar, genit(tc, need_to_add_var = typevar, depth = depth + 1))

    # condition for when no constraints other than GEnd (so just exclude those roles) but enough roles free to do sth, and we missed the above case, in which case we introduce a new msg w given probability
    if all(not c or isinstance(c, GEnd) for c in constraints.values()) and len([ c for c in constraints.values() if not c ]) > 1 and prob(P_NEW_MSG(depth)):

        eligible_roles = [ r for r, c in constraints.items() if not c ]
        p, q = np.random.choice(eligible_roles, 2, replace = False)
        gcomm = GComm(p, q, { })

        for i in range(10):

            if prob(P_STOP_BRANCH) and len(gcomm.choices) > 0:
                break
            
            tc = { r : project(next(iter(gcomm.choices.values())), r) for r in constraints.keys() } if gcomm.choices else copy.deepcopy(constraints)
            gcomm.choices[Label.next()] = genit(tc, need_to_add_var = need_to_add_var if i == 0 else None, depth = depth + 1)

        return gcomm

    if need_to_add_var:

        return GVar(need_to_add_var)

    # if didnt hit any of the above conditions then end the branch
    return GEnd()


def unfold_recs(protocol, body_copy=None, cycle=0):
    """
    Unfold recursive definitions in a protocol.
    
    This creates the 'coinductive' version of a protocol by unfolding
    rec/continue patterns into explicit repetitions.
    """
    if isinstance(protocol, GEnd):
        return GEnd()
    
    if isinstance(protocol, GRec):
        # if prob(0.3) or cycle >= 4:  # 30% chance to keep, 70% to unfold
            # return protocol
        # else:
            # Unfold: add this GRec to unfolding context and return continuation without the GRec wrapper
        body_copy = copy.deepcopy(protocol.cont)
        return GRec(protocol.label, unfold_recs(protocol.cont, body_copy, cycle))

    if isinstance(protocol, GVar):
        if prob(0.5) and body_copy is not None and cycle < 3:
            return unfold_recs(body_copy, body_copy, cycle + 1)
        return protocol
    
    if isinstance(protocol, GComm):
        new_choices = { l: unfold_recs(c, body_copy, cycle) for l, c in protocol.choices.items() }
        return GComm(protocol.sender, protocol.receiver, new_choices)
    
    return protocol


def projectable(gcomm):
    """Verify that a GComm projects successfully for all roles."""
    roles = gcomm.roles()
    try:
        for role in roles:
            project(gcomm, role)
        return True
    
    except Exception as e:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Training Data Generation (Example Usage)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    
    TARGET_COUNT = 100000
    pairs = []

    while len(pairs) < TARGET_COUNT:

        gcomm = genitcallerdud()

        if not projectable(gcomm):
            raise Exception("hooo duda")

        coinductive_gcomm = unfold_recs(gcomm)

        if projectable(coinductive_gcomm) and 1 < gcomm.size() < 15 and 2 < coinductive_gcomm.size() < 30:
            pairs.append([coinductive_gcomm.to_compact_string(), gcomm.to_compact_string()])
            print(f"Collected {len(pairs)}/{TARGET_COUNT}")

    with open("samples100k.json", "w") as f:
        json.dump(pairs, f, indent=2)

    print(f"Saved {len(pairs)} pairs to samples100k.json")
