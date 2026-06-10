#!/usr/bin/env groovy
//
// parse_owl.groovy — OWL → EL++ normal-form JSON
//
// Usage:
//   groovy parse_owl.groovy <ontology.ofn> [output.json]
//
// Reads an OWL ontology with the OWL API 5 reference implementation
// (pulled via @Grab) and emits a JSON document containing one
// normalised axiom per entry. The axiom shapes follow the NF1–NF7
// classification of Kazakov, Krötzsch & Simančík (JAR 2014, §3),
// matching baobab.elpp.axioms in the Python package.
//
// Supported OWL constructs:
//   * Declaration  (Class, ObjectProperty, NamedIndividual)
//   * SubClassOf   (atomic, conjunction, ∃R.A on either side, owl:Nothing,
//                   ObjectOneOf nominals on either side)
//   * EquivalentClasses                                 — split into 2 SubClassOf
//   * DisjointClasses (n-ary)                           — pairwise NF2 with ⊥
//   * SubObjectPropertyOf  (atomic and PropertyChain)
//   * EquivalentObjectProperties                        — split into 2 SubObjectPropertyOf
//   * ClassAssertion        — emitted as NFnomL ({a} ⊑ B)
//
// OWL 2 EL nominals (ObjectOneOf with exactly one individual) are
// supported on both sides of SubClassOf and via ClassAssertion.  The
// formal SCC-factorisation theorem (paper Lemma scc-factor) is proved
// for the nominal-free fragment; nominal axioms are handled by the
// algorithm but not yet covered by the formalised decomposition theorem.
//
// Constructs outside the EL++ profile (∀, ⊔, ¬, cardinality, datatypes,
// ObjectOneOf with multiple individuals, etc.) cause the script to
// fail loudly so the user knows the ontology is not in scope.
//
@Grapes([
    @Grab(group='net.sourceforge.owlapi', module='owlapi-distribution', version='5.5.0'),
    @Grab(group='org.codehaus.groovy', module='groovy-json', version='3.0.21')
])

import org.semanticweb.owlapi.apibinding.OWLManager
import org.semanticweb.owlapi.model.*
import groovy.json.JsonOutput

if (args.size() < 1) {
    System.err.println("usage: groovy parse_owl.groovy <ontology.ofn> [output.json]")
    System.exit(2)
}
def inputPath  = args[0]
def outputPath = args.size() >= 2 ? args[1] : null

def manager = OWLManager.createOWLOntologyManager()
def ontology = manager.loadOntologyFromOntologyDocument(new File(inputPath))

// ----- short-name helper -------------------------------------------------
//
// We strip prefixes and use the local name. The four benchmark
// ontologies are built so that local names are unique within an
// ontology, which is the only thing the saturation engine needs.
def shortName = { OWLEntity e -> e.getIRI().getShortForm() }
def TOP    = "⊤"
def BOTTOM = "⊥"

def className = { OWLClassExpression ce ->
    if (ce.isOWLThing())   return TOP
    if (ce.isOWLNothing()) return BOTTOM
    if (ce instanceof OWLClass) return shortName(ce)
    throw new IllegalArgumentException("not a named class: ${ce}")
}
def roleName = { OWLObjectPropertyExpression pe ->
    if (pe instanceof OWLObjectProperty) return shortName(pe)
    throw new IllegalArgumentException("inverse / complex role not in EL++: ${pe}")
}

// ----- accumulator -------------------------------------------------------
def axioms      = []                  // list of {nf:..., ...}
def conceptNames = [] as Set
def roleNames    = [] as Set

// ----- per-axiom translation --------------------------------------------
//
// We dispatch on each axiom kind. Anything we can't translate raises an
// IllegalArgumentException so failures are loud.
//
def emitNF1 = { String sub, String sup ->
    axioms << [nf: 'NF1', sub: sub, sup: sup]
    if (sub != TOP && sub != BOTTOM) conceptNames << sub
    if (sup != TOP && sup != BOTTOM) conceptNames << sup
}
def emitNF2 = { String sub1, String sub2, String sup ->
    axioms << [nf: 'NF2', sub1: sub1, sub2: sub2, sup: sup]
    [sub1, sub2, sup].each { if (it != TOP && it != BOTTOM) conceptNames << it }
}
def emitNF3 = { String sub, String role, String filler ->
    axioms << [nf: 'NF3', sub: sub, role: role, filler: filler]
    [sub, filler].each { if (it != TOP && it != BOTTOM) conceptNames << it }
    roleNames << role
}
def emitNF4 = { String role, String filler, String sup ->
    axioms << [nf: 'NF4', role: role, filler: filler, sup: sup]
    [filler, sup].each { if (it != TOP && it != BOTTOM) conceptNames << it }
    roleNames << role
}
def emitNF5 = { String sub ->
    axioms << [nf: 'NF5', sub: sub]
    if (sub != TOP && sub != BOTTOM) conceptNames << sub
}
def emitNF6 = { String sub, String sup ->
    axioms << [nf: 'NF6', sub: sub, sup: sup]
    roleNames << sub
    roleNames << sup
}
def emitNF7 = { String r1, String r2, String sup ->
    axioms << [nf: 'NF7', r1: r1, r2: r2, sup: sup]
    [r1, r2, sup].each { roleNames << it }
}
// Nominal axioms — added for OWL 2 EL coverage (ObjectOneOf).
def individualNames = [] as Set
def emitNFnomR = { String sub, String indiv ->
    axioms << [nf: 'NFnomR', sub: sub, indiv: indiv]
    if (sub != TOP && sub != BOTTOM) conceptNames << sub
    individualNames << indiv
}
def emitNFnomL = { String indiv, String sup ->
    axioms << [nf: 'NFnomL', indiv: indiv, sup: sup]
    if (sup != TOP && sup != BOTTOM) conceptNames << sup
    individualNames << indiv
}
// Helper: extract the single individual short-name from an ObjectOneOf
// of arity 1.  EL profile permits only singleton nominals; we reject
// ObjectOneOf with multiple individuals (which OWL 2 RL/QL allow).
def nominalIndividual = { OWLClassExpression ce ->
    if (!(ce instanceof OWLObjectOneOf))
        throw new IllegalArgumentException("expected ObjectOneOf: ${ce}")
    def inds = ce.getIndividuals()
    if (inds.size() != 1)
        throw new IllegalArgumentException(
            "OWL 2 EL nominal must be ObjectOneOf with exactly one individual: ${ce}")
    return shortName(inds.iterator().next())
}

// SubClassOf with arbitrary lhs/rhs — recognise NF1–NF5 shapes.
def handleSubClassOf
handleSubClassOf = { OWLClassExpression sub, OWLClassExpression sup ->
    // Right-hand side ⊥ ⟹ NF5
    if (sup.isOWLNothing()) {
        // sub may itself be a conjunction (NF2 with ⊥) or an existential
        if (sub instanceof OWLObjectIntersectionOf) {
            def parts = sub.getOperandsAsList()
            if (parts.size() == 2 && parts.every { it instanceof OWLClass }) {
                emitNF2(className(parts[0]), className(parts[1]), BOTTOM)
                return
            }
        }
        if (sub instanceof OWLClass) {
            emitNF5(className(sub))
            return
        }
        throw new IllegalArgumentException("unsupported lhs of ⊑ ⊥: ${sub}")
    }
    // Conjunction on the right ⟹ split into one SubClassOf per conjunct.
    // ``A ⊑ B ⊓ C`` is equivalent to ``A ⊑ B`` ∧ ``A ⊑ C``; this is the
    // standard ELK normalisation step for right-conjunctions and lets
    // us write ``A ≡ B ⊓ C`` directly in OWL without inventing fresh
    // names by hand.
    if (sup instanceof OWLObjectIntersectionOf) {
        sup.getOperandsAsList().each { handleSubClassOf(sub, it) }
        return
    }
    // Existential on right ⟹ NF3
    if (sup instanceof OWLObjectSomeValuesFrom) {
        def role   = roleName(sup.getProperty())
        def filler = sup.getFiller()
        if (sub instanceof OWLClass && filler instanceof OWLClass) {
            emitNF3(className(sub), role, className(filler))
            return
        }
        throw new IllegalArgumentException("NF3 requires named sub and named filler: ${sub} ⊑ ∃${role}.${filler}")
    }
    // Existential on left ⟹ NF4
    if (sub instanceof OWLObjectSomeValuesFrom) {
        def role   = roleName(sub.getProperty())
        def filler = sub.getFiller()
        if (filler instanceof OWLClass && sup instanceof OWLClass) {
            emitNF4(role, className(filler), className(sup))
            return
        }
        throw new IllegalArgumentException("NF4 requires named filler and named sup: ∃${role}.${filler} ⊑ ${sup}")
    }
    // Conjunction on left ⟹ NF2
    if (sub instanceof OWLObjectIntersectionOf) {
        def parts = sub.getOperandsAsList()
        if (parts.size() == 2 && parts.every { it instanceof OWLClass } && sup instanceof OWLClass) {
            emitNF2(className(parts[0]), className(parts[1]), className(sup))
            return
        }
        // n-ary intersection ⟹ chain via fresh names is *not* done here;
        // hand-written ontologies use binary conjunctions only.
        throw new IllegalArgumentException("NF2 requires a binary conjunction of named classes: ${sub}")
    }
    // Nominal on the right ⟹ NFnomR (A ⊑ {a})
    if (sup instanceof OWLObjectOneOf && sub instanceof OWLClass) {
        emitNFnomR(className(sub), nominalIndividual(sup))
        return
    }
    // Nominal on the left ⟹ NFnomL ({a} ⊑ B)
    if (sub instanceof OWLObjectOneOf && sup instanceof OWLClass) {
        emitNFnomL(nominalIndividual(sub), className(sup))
        return
    }
    // Plain inclusion ⟹ NF1
    if (sub instanceof OWLClass && sup instanceof OWLClass) {
        emitNF1(className(sub), className(sup))
        return
    }
    throw new IllegalArgumentException("unsupported SubClassOf shape: ${sub} ⊑ ${sup}")
}

// ----- main loop ---------------------------------------------------------
ontology.getAxioms().each { OWLAxiom ax ->
    switch (ax) {
        case OWLDeclarationAxiom:
            def e = ax.getEntity()
            if (e instanceof OWLClass)          conceptNames << shortName(e)
            else if (e instanceof OWLObjectProperty) roleNames << shortName(e)
            // ignore data/annotation property declarations
            break

        case OWLSubClassOfAxiom:
            handleSubClassOf(ax.getSubClass(), ax.getSuperClass())
            break

        case OWLEquivalentClassesAxiom:
            // Split A ≡ B (≡ C ...) into all directed pairs A ⊑ X. The
            // protein ontology uses the form  RegulatoryProtein ≡
            // Enzyme ⊓ DnaBinding, which becomes one NF1 from
            // RegulatoryProtein into each conjunct (after we *also*
            // generate the reverse NF2). The reverse direction is the
            // load-bearing one for the R⊓ rule.
            def list = ax.getClassExpressionsAsList()
            for (int i = 0; i < list.size(); i++) {
                for (int j = 0; j < list.size(); j++) {
                    if (i == j) continue
                    handleSubClassOf(list[i], list[j])
                }
            }
            break

        case OWLDisjointClassesAxiom:
            def list = ax.getClassExpressionsAsList()
            // Pairwise NF2 with ⊥
            for (int i = 0; i < list.size(); i++) {
                for (int j = i + 1; j < list.size(); j++) {
                    if (list[i] instanceof OWLClass && list[j] instanceof OWLClass) {
                        emitNF2(className(list[i]), className(list[j]), BOTTOM)
                    } else {
                        throw new IllegalArgumentException("DisjointClasses requires named classes: ${list[i]}, ${list[j]}")
                    }
                }
            }
            break

        case OWLSubObjectPropertyOfAxiom:
            def sub = ax.getSubProperty()
            def sup = ax.getSuperProperty()
            if (sub instanceof OWLObjectProperty) {
                emitNF6(roleName(sub), roleName(sup))
            } else {
                throw new IllegalArgumentException("expected SubObjectPropertyChainOfAxiom: ${ax}")
            }
            break

        case OWLSubPropertyChainOfAxiom:
            def chain = ax.getPropertyChain()
            if (chain.size() != 2) {
                throw new IllegalArgumentException("only binary property chains are in EL++ NF7: ${chain}")
            }
            emitNF7(roleName(chain[0]), roleName(chain[1]), roleName(ax.getSuperProperty()))
            break

        case OWLEquivalentObjectPropertiesAxiom:
            def props = ax.getProperties() as List
            for (int i = 0; i < props.size(); i++) {
                for (int j = 0; j < props.size(); j++) {
                    if (i != j) emitNF6(roleName(props[i]), roleName(props[j]))
                }
            }
            break

        case OWLAnnotationAxiom:
        case OWLAnnotationAssertionAxiom:
            break  // annotations are ignored

        case OWLClassAssertionAxiom:
            // ABox class assertion `B(a)` ≡ `{a} ⊑ B`.  Emit as NFnomL.
            def aIndiv = ax.getIndividual()
            def aClass = ax.getClassExpression()
            if (aIndiv instanceof OWLNamedIndividual && aClass instanceof OWLClass) {
                emitNFnomL(shortName(aIndiv), className(aClass))
            } else {
                throw new IllegalArgumentException(
                    "ClassAssertion requires named individual and named class in EL++: ${ax}")
            }
            break

        default:
            throw new IllegalArgumentException("axiom not in EL++ profile: ${ax} (${ax.getAxiomType()})")
    }
}

def out = [
    iri:             ontology.getOntologyID().getOntologyIRI().orElse(null)?.toString() ?: "",
    conceptNames:    conceptNames.sort(),
    roleNames:       roleNames.sort(),
    individualNames: individualNames.sort(),
    axioms:          axioms,
]
def json = JsonOutput.prettyPrint(JsonOutput.toJson(out))

if (outputPath != null) {
    new File(outputPath).text = json
} else {
    println json
}
