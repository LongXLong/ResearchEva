"""Scope-preserving Python AST and Tree-sitter adapters.

The JSON-compatible result is also the incremental re-binding input. Syntax
and binding coverage are independent; a parsed receiver is never a guessed
whole-repository leaf-name match.
"""
from __future__ import annotations

import ast
import hashlib
import re
import warnings
from typing import Any

GRAMMARS = {
    "JavaScript": "javascript", "TypeScript": "typescript", "C": "c",
    "C++": "cpp", "C/C++": "cpp", "Java": "java", "Kotlin": "kotlin",
    "Go": "go", "Rust": "rust", "C#": "csharp", "PHP": "php", "Ruby": "ruby",
}
SUPPORTED = frozenset({"Python", *GRAMMARS})

#: JSX needs its own grammar: the plain TypeScript one reports a syntax error for
#: any file containing it, and a broken tree loses every declaration in the file.
#: The pack ships `tsx` but no `jsx`, so `tsx` serves both extensions.
JSX_GRAMMAR = "tsx"
JSX_SUFFIXES = (".tsx", ".jsx")

#: Cheap JSX evidence for files whose extension does not declare it: a closing or
#: self-closing tag, or a fragment. Deliberately narrow so ordinary TypeScript
#: generics and comparison expressions do not trigger a second parse.
_JSX_MARKUP = re.compile(r"</[A-Za-z][\w.:]*>|<[A-Za-z][\w.:]*\s[^<>]*/?>|<>|</>")


def _looks_like_jsx(raw: bytes) -> bool:
    return bool(_JSX_MARKUP.search(raw.decode("utf-8", "replace")))


def value(kind: str, **fields: Any) -> dict[str, Any]:
    return {"kind": kind, **fields}


def py_expr(node: ast.AST | None) -> dict[str, Any]:
    if isinstance(node, ast.Name):
        return value("name", name=node.id, at_line=node.lineno)
    if isinstance(node, ast.Attribute):
        return value("member", base=py_expr(node.value), name=node.attr)
    if isinstance(node, ast.Call):
        return value("call", callee=py_expr(node.func), args=[py_expr(a) for a in node.args],
                     kwargs={k.arg: py_expr(k.value) for k in node.keywords if k.arg})
    if isinstance(node, ast.Constant):
        return value("literal", value=node.value if isinstance(node.value, (str, int, float, bool)) else None)
    if isinstance(node, ast.Lambda):
        return value("name", name=f"<lambda@{node.lineno}:{node.col_offset}>")
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return value("container", items=[py_expr(x) for x in node.elts], tuple=isinstance(node,ast.Tuple),allocation=f'{node.lineno}:{node.col_offset}')
    if isinstance(node, ast.IfExp):
        return value('collection', items=[py_expr(node.body), py_expr(node.orelse)])
    if isinstance(node, ast.Dict):
        return value('mapping', entries=[{'key':py_expr(k),'value':py_expr(v)} for k,v in zip(node.keys,node.values)],allocation=f'{node.lineno}:{node.col_offset}')
    if isinstance(node, ast.Subscript):
        if isinstance(node.slice,ast.Slice):return value('slice',base=py_expr(node.value))
        return value('element', base=py_expr(node.value),key=py_expr(node.slice))
    return value("unknown")


def py_annotation(node: ast.AST | None) -> dict:
    """Declared receiver types, including forward references and nullable unions.

    Generic containers are not their element type; only Optional/Union/Annotated
    wrappers describe the receiver itself. No annotation expression is executed.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            return py_annotation(ast.parse(node.value, mode='eval').body)
        except SyntaxError:
            return value('unknown')
    if isinstance(node, (ast.Name, ast.Attribute)):
        return value('typed', name=ast.unparse(node))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return value('collection', items=[py_annotation(node.left), py_annotation(node.right)])
    if isinstance(node, ast.Constant) and node.value is None:
        return value('collection', items=[])
    if isinstance(node, ast.Subscript):
        wrapper=ast.unparse(node.value).rsplit('.', 1)[-1]
        items=node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if wrapper in {'Optional', 'Union', 'Annotated'}:
            return value('collection', items=[py_annotation(x) for x in (items[:1] if wrapper=='Annotated' else items)])
        if wrapper in {'List','list','Set','set','Sequence','Iterable','Iterator','Collection','Tuple','tuple'}:
            return value('container', items=[py_annotation(x) for x in items if not isinstance(x,ast.Constant) or x.value is not Ellipsis],uniform=wrapper not in {'Tuple','tuple'},tuple=wrapper in {'Tuple','tuple'})
        if wrapper in {'Dict','dict','Mapping','MutableMapping'} and len(items)==2:
            return value('mapping',entries=[{'key':py_annotation(items[0]),'value':py_annotation(items[1])}],uniform=True)
    return value('unknown')


def expr_text(expr: dict) -> str:
    k = expr.get("kind")
    if k == "name":
        return expr["name"]
    if k == "member":
        return expr_text(expr["base"]) + "." + expr["name"]
    if k == "call":
        return expr_text(expr["callee"]) + "()"
    return ""


def unit(symbol: str, kind: str, line: int, end: int, parent: str | None, owner: str = "",
         column: int = 0) -> dict:
    # `column` is carried so two same-named units on one line can be told apart.
    # A minified file puts every function on line 1, which is where a line-only
    # suffix collapsed twelve distinct functions into one symbol.
    return dict(symbol=symbol, kind=kind, line=line, end=end, parent=parent,
                owner=owner, column=column, bindings={}, sites=[], returns=[], inputs=[],
                decorators=[])


class PythonParser:
    def __init__(self, text: str):
        self.text = text
        self.units = [unit("", "module", 1, max(1, len(text.splitlines())), None)]
        self.classes: dict[str, dict] = {}
        self.branch = None

    def bind(self, u: dict, name: str, expr: dict, line: int = 0):
        # Retain alternatives; a branch assignment is not a unique type proof.
        rows = u["bindings"].setdefault(name, [])
        item = dict(expr, line=line)
        if self.branch:
            item.update(branch_group=self.branch[0], branch_arm=self.branch[1], branch_total=self.branch[2])
        if item not in rows:
            rows.append(item)

    def site(self, u: dict, node: ast.Call, **extra):
        u["sites"].append(dict(line=node.lineno, column=node.col_offset,
                              callee=py_expr(node.func), args=[py_expr(a) for a in node.args],
                              kwargs={k.arg: py_expr(k.value) for k in node.keywords if k.arg}, **extra))

    def walk(self, node: ast.AST, u: dict, prefix: str = "", owner: str = ""):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            name = node.name if not isinstance(node, ast.Lambda) else f"<lambda@{node.lineno}:{node.col_offset}>"
            symbol = f"{prefix}.{name}" if prefix else name
            self.bind(u, name, value("symbol", symbol=symbol), node.lineno)
            parent = u["symbol"]
            if u["kind"] == "class_body":
                parent = u["parent"]  # Python methods do not close over class locals.
            first_line = min([node.lineno, *(d.lineno for d in getattr(node, 'decorator_list', []))])
            new = unit(symbol, "method" if owner else "function", first_line,
                       getattr(node, "end_lineno", node.lineno), parent, owner, node.col_offset)
            new["decorators"] = [ast.unparse(d) for d in getattr(node, "decorator_list", [])]
            arguments = node.args
            args = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
            new["inputs"] = [a.arg for a in args]
            for i, a in enumerate(args):
                v = value("instance", symbol=owner) if owner and i == 0 and a.arg == "self" else (
                    value("class", symbol=owner) if owner and i == 0 and a.arg == "cls" else
                    value("parameter", annotation=py_annotation(a.annotation)))
                self.bind(new, a.arg, v)
            positional=[*arguments.posonlyargs, *arguments.args]
            for a, default in zip(positional[-len(arguments.defaults):], arguments.defaults):
                if default:
                    new.setdefault("defaults", {})[a.arg] = py_expr(default)
            for a, default in zip(arguments.kwonlyargs, arguments.kw_defaults):
                if default is not None:
                    new.setdefault('defaults', {})[a.arg] = py_expr(default)
            new['return_annotation']=py_annotation(getattr(node, 'returns', None))
            for arg in (arguments.vararg, arguments.kwarg):
                if arg:
                    self.bind(new, arg.arg, value("parameter"))
            self.units.append(new)
            for d in [*getattr(node, "decorator_list", []), *arguments.defaults,
                      *(x for x in arguments.kw_defaults if x is not None)]:
                self.walk(d, u, prefix, owner)
            for d in getattr(node, "decorator_list", []):
                if isinstance(d, ast.Call):
                    self.site(u, d, registration_target=symbol, decorator=True)
            body = node.body if isinstance(node.body, list) else [node.body]
            for stmt in body:
                self.walk(stmt, new, symbol, owner)
            if isinstance(node, ast.Lambda):
                new['returns'].append(py_expr(node.body))
            return
        if isinstance(node, ast.ClassDef):
            symbol = f"{prefix}.{node.name}" if prefix else node.name
            self.bind(u, node.name, value("class", symbol=symbol), node.lineno)
            self.classes[symbol] = dict(bases=[py_expr(b) for b in node.bases], fields={}, context=u["symbol"])
            constructor = unit(symbol, "constructor", node.lineno, node.end_lineno, u["symbol"], symbol,
                               node.col_offset)
            constructor["constructs"] = symbol
            self.units.append(constructor)
            body = unit(f"<class-body:{symbol}>", "class_body", node.lineno, node.end_lineno, u["symbol"],
                        symbol, node.col_offset)
            self.units.append(body)
            u["sites"].append(dict(line=node.lineno, column=node.col_offset,
                                  callee=value("symbol", symbol=body["symbol"]), args=[], kwargs={}, edge_kind="class_initialization"))
            for b in [*node.bases, *node.decorator_list]:
                self.walk(b, u, prefix, owner)
            for stmt in node.body:
                self.walk(stmt, body, symbol, symbol)
            return
        if isinstance(node, ast.If) and ast.unparse(node.test).replace('"', "'") in {
                "__name__ == '__main__'", "'__main__' == __name__"}:
            main = unit(f"<main@{node.lineno}>", "entry_block", node.lineno, node.end_lineno, u["symbol"])
            main["entry_reason"] = "python_main_guard"
            self.units.append(main)
            for stmt in node.body:
                self.walk(stmt, main, prefix, owner)
            for stmt in node.orelse:
                self.walk(stmt, u, prefix, owner)
            return
        if isinstance(node, ast.Import):
            for a in node.names:
                self.bind(u, a.asname or a.name.split(".")[0], value("import", module=a.name if a.asname else a.name.split('.')[0], member=""), node.lineno)
                u["sites"].append(dict(line=node.lineno, column=node.col_offset, callee=value("load", module=a.name), args=[], kwargs={}))
            return
        if isinstance(node, ast.If):
            previous = self.branch
            arms=[];current=node
            while True:
                self.walk(current.test,u,prefix,owner);arms.append(current.body)
                if len(current.orelse)==1 and isinstance(current.orelse[0],ast.If):current=current.orelse[0]
                else:arms.append(current.orelse);break
            for arm, statements in enumerate(arms):
                self.branch = (node.lineno, arm, len(arms))
                for stmt in statements:
                    self.walk(stmt, u, prefix, owner)
            self.branch = previous
            return
        if isinstance(node, ast.ImportFrom):
            mod = "." * node.level + (node.module or "")
            for a in node.names:
                self.bind(u, a.asname or a.name, value("import", module=mod, member=a.name), node.lineno)
            u["sites"].append(dict(line=node.lineno, column=node.col_offset, callee=value("load", module=mod), args=[], kwargs={}))
            return
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            rhs = py_expr(node.value)
            if isinstance(node, ast.AnnAssign):
                annotation=py_annotation(node.annotation)
                if isinstance(node.target,ast.Name):
                    u.setdefault('annotations',{})[node.target.id]=annotation
                elif isinstance(node.target,ast.Attribute) and isinstance(node.target.value,ast.Name) and node.target.value.id in {'self','cls'}:
                    u.setdefault('annotations',{})[ast.unparse(node.target)]=annotation
                if node.value is None:rhs=annotation
                elif annotation.get('kind')!='unknown':rhs=value('annotated',actual=rhs,annotation=annotation)
            for target in targets:
                if isinstance(target, ast.Name):
                    declaration=u.get('annotations',{}).get(target.id)
                    assigned=value('annotated',actual=rhs,annotation=declaration) if declaration and not isinstance(node,ast.AnnAssign) else rhs
                    self.bind(u, target.id, assigned, node.lineno)
                    if owner and u['kind']=='class_body':
                        self.classes[owner]['fields'].setdefault(target.id,[]).append(dict(assigned,context=u['symbol']))
                elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id in {"self", "cls"} and owner:
                    rows = self.classes[owner]["fields"].setdefault(target.attr, [])
                    declaration=u.get('annotations',{}).get(ast.unparse(target))
                    assigned=value('annotated',actual=rhs,annotation=declaration) if declaration and not isinstance(node,ast.AnnAssign) else rhs
                    rows.append(dict(assigned, context=u["symbol"]))
                elif isinstance(target, ast.Attribute):
                    self.bind(u, ast.unparse(target), rhs, node.lineno)
                elif isinstance(target, (ast.Tuple, ast.List)):
                    for index,part in enumerate(target.elts):
                        if isinstance(part, ast.Name):
                            assigned=value('element',base=rhs,index=index)
                            declaration=u.get('annotations',{}).get(part.id)
                            if declaration:assigned=value('annotated',actual=assigned,annotation=declaration)
                            self.bind(u, part.id, assigned, node.lineno)
        if isinstance(node, ast.Return):
            u["returns"].append(py_expr(node.value))
        if isinstance(node,(ast.With,ast.AsyncWith)):
            for item in node.items:
                if isinstance(item.optional_vars,ast.Name):
                    self.bind(u,item.optional_vars.id,value('context_enter',base=py_expr(item.context_expr)),node.lineno)
        if isinstance(node,(ast.For,ast.AsyncFor)) and isinstance(node.target,ast.Name):
            self.bind(u,node.target.id,value('element',base=py_expr(node.iter)),node.lineno)
        elif isinstance(node,(ast.For,ast.AsyncFor)) and isinstance(node.target,(ast.Tuple,ast.List)):
            for index,part in enumerate(node.target.elts):
                if isinstance(part,ast.Name):self.bind(u,part.id,value('element',base=py_expr(node.iter),index=index,iterate=True),node.lineno)
        if isinstance(node, ast.Call):
            self.site(u, node)
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            for n in node.names:
                u.setdefault("redirects", {})[n] = "global" if isinstance(node, ast.Global) else "nonlocal"
        for child in ast.iter_child_nodes(node):
            self.walk(child, u, prefix, owner)

    def parse(self) -> dict:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', SyntaxWarning)
                tree = ast.parse(self.text)
        except SyntaxError as exc:
            return dict(units=[], classes={}, error=f"{exc.msg}:{exc.lineno}", parser="python_ast")
        for stmt in tree.body:
            self.walk(stmt, self.units[0])
        return dict(units=self.units, classes=self.classes, error="", parser="python_ast")


FUNCTION_NODES = {
    "function_definition", "function_declaration", "function_item", "method_declaration",
    "method_definition", "constructor_declaration", "function_expression", "arrow_function",
    "generator_function", "generator_function_declaration", "method", "singleton_method",
    "anonymous_function", "lambda_expression", "closure_expression", "local_function_statement",
}
TYPE_NODES = {"class_declaration", "class_specifier", "struct_specifier", "struct_item",
              "interface_declaration", "enum_declaration", "enum_item", "trait_item", "type_spec"}
CALL_NODES = {"call_expression", "method_invocation", "invocation_expression",
              "function_call_expression", "member_call_expression", "scoped_call_expression",
              "call", "new_expression", "object_creation_expression"}
#: Namespace prefixes naming a library the repository does not contain. A field or
#: variable whose type comes from one of these does invoke that type's constructor,
#: but the repository can never define it, so recording the type as a call site
#: manufactures an unresolved call instead of evidence. Measured on a C++
#: repository, 3,090 of 6,536 unresolved sites were implicit constructors of
#: standard-library types (`std::string`, `std::optional<uint32_t>`, ...).
LIBRARY_NAMESPACES = frozenset({
    "std", "boost", "absl", "google", "fmt", "spdlog", "glog", "gflags", "gtest",
    "testing", "cv", "Eigen", "nlohmann", "grpc", "tbb", "arrow", "torch", "c10",
    "ATen", "cuda", "hip", "sycl", "pybind11", "CLI", "asio", "folly", "llvm",
})


class SyntaxParser:
    def __init__(self, text: str, language: str, path: str = ""):
        self.raw = text.encode("utf-8")
        self.language = language
        self.path = str(path or "")
        self.units = [unit("", "module", 1, max(1, len(text.splitlines())), None)]
        self.classes: dict[str, dict] = {}
        self.namespace = ""
        self.imports = []
        self.package = ""
        self.implementations = []

    def text(self, n) -> str:
        return self.raw[n.start_byte:n.end_byte].decode("utf-8") if n else ""

    def library_type(self, node) -> bool:
        """Is this type name owned by a library rather than by the repository?

        Used to decide whether a declaration's implicit constructor is a call the
        repository could define. ``std::string ip;`` constructs a string, but no
        definition for it can appear in this repository, so the edge is library
        knowledge rather than a call to track.
        """
        text = self.text(node).lstrip(":*& \t")
        return text.split("::", 1)[0].strip() in LIBRARY_NAMESPACES

    def _exported_ancestor(self, node, depth: int = 4) -> bool:
        """Does an enclosing ``export`` statement cover this node?

        ``export function f()`` puts the statement directly above the declaration,
        while ``export const f = () => {}`` puts it two levels up. Walking the
        chain covers every form without enumerating them.
        """
        parent = getattr(node, "parent", None)
        for _ in range(depth):
            if parent is None:
                return False
            if parent.type in {"export_statement", "export_declaration"}:
                return True
            parent = getattr(parent, "parent", None)
        return False

    def field(self, n, *names):
        for name in names:
            child = n.child_by_field_name(name)
            if child:
                return child
        return None

    def ident(self, n) -> str:
        if not n:
            return ""
        if n.type in {"function_declarator", "pointer_declarator", "reference_declarator", "parenthesized_declarator"}:
            return self.ident(self.field(n, "declarator") or next(iter(n.named_children), None))
        return self.text(n).replace("::", ".").strip()

    def callable_node(self, n):
        # Explicit type arguments do not change a syntactic callee's scope.
        # Keep its name/receiver; no template argument is evaluated here.
        while n and n.type in {'generic_function','template_function','template_method'}:
            child=self.field(n,'function','name')
            if not child or child==n:
                break
            n=child
        return n

    def expr(self, n) -> dict:
        if not n:
            return value("unknown")
        if n.type in {'generic_function','template_function','template_method'}:
            unwrapped=self.callable_node(n)
            return self.expr(unwrapped) if unwrapped!=n else value('unknown')
        t = n.type
        if t in {"identifier", "type_identifier", "simple_identifier", "property_identifier", "name",
                 "field_identifier", "namespace_identifier", "constant", "variable_name", "this", "self", "super"}:
            return value("name", name=self.text(n).lstrip("$"))
        if t in {"string", "string_literal", "interpreted_string_literal", "raw_string_literal", "encapsed_string"}:
            return value("literal", value=self.text(n).strip("\"'`"))
        if t in {"member_expression", "member_access_expression", "field_expression", "selector_expression",
                 "qualified_identifier", "scoped_identifier", "scoped_type_identifier", "navigation_expression"}:
            base = self.field(n, "object", "expression", "argument", "operand", "scope", "path")
            member = self.field(n, "property", "name", "field")
            if not base and n.named_children:
                base = n.named_children[0]
                last = n.named_children[-1]
                member = last.named_children[-1] if last.type == "navigation_suffix" else last
            result=value("member", base=self.expr(base), name=self.text(self.callable_node(member)))
            if self.language in {'C++','C/C++'} and t=='field_expression' and any(c.type=='->' for c in n.children):
                result['indirect']=True
            return result
        if t in CALL_NODES:
            callee, args = self.call(n)
            if t in {"new_expression", "object_creation_expression"}:
                return value("construct", callee=callee, args=args)
            return value("call", callee=callee, args=args)
        if t in {'subscript_expression','index_expression','array_access'}:
            base=self.field(n,'argument','array','object') or n.named_children[0]
            return value('element',base=self.expr(base))
        if t == "composite_literal":
            return value("construct", callee=self.expr(self.field(n, "type")), args=[])
        if self.language=='Rust' and t=='struct_expression':
            return value('construct',callee=self.expr(self.field(n,'name') or n.named_children[0]),args=[])
        if self.language=='Rust' and t=='generic_type':
            return self.expr(self.field(n,'type') or n.named_children[0])
        if t in FUNCTION_NODES:
            return value("name", name=self.function_name(n))
        if t in {"method_reference", "callable_reference"}:
            receiver = self.field(n, "object")
            if not receiver and len(n.named_children) > 1:
                receiver = n.named_children[0]
            name = self.field(n, "name") or (n.named_children[-1] if n.named_children else None)
            return value("member", base=self.expr(receiver), name=self.text(name)) if receiver else self.expr(name)
        if t == 'object':
            members = {}
            for c in n.named_children:
                if c.type == 'pair':
                    members[self.text(self.field(c, 'key')).strip('"\'')] = self.expr(self.field(c, 'value'))
                elif c.type in {'shorthand_property_identifier', 'identifier'}:
                    members[self.text(c)] = value('name', name=self.text(c))
            return value('object', members=members)
        if t in {"array", "array_creation_expression", "array_expression", "dictionary"}:
            return value("collection", items=[self.expr(c) for c in n.named_children])
        if t in {"parenthesized_expression", "await_expression", "expression_list", 'reference_expression', 'unary_expression'} and n.named_children:
            return self.expr(n.named_children[-1])
        return value("unknown")

    def call(self, n) -> tuple[dict, list]:
        t = n.type
        f = self.field(n, "function", "constructor", "type")
        if t in {"method_invocation", "member_call_expression", "scoped_call_expression", "call"}:
            name = self.field(n, "name", "method")
            receiver = self.field(n, "object", "receiver", "scope")
            fexpr = value("member", base=self.expr(receiver), name=self.text(name)) if receiver else self.expr(name)
        else:
            if not f and n.named_children:
                f = n.named_children[0]
            fexpr = self.expr(f)
        args = self.field(n, "arguments")
        if self.language == "Kotlin":
            suffix = next((c for c in n.named_children if c.type == "call_suffix"), None)
            args = next((c for c in suffix.named_children if c.type == "value_arguments"), None) if suffix else None
        return fexpr, [self.expr(c.named_children[-1] if c.type in {"argument", "value_argument"} and c.named_children else c)
                       for c in (args.named_children if args else [])]

    def function_name(self, n) -> str:
        name = self.field(n, "name", "declarator")
        if n.type in {'lambda_expression', 'closure_expression'}:
            name = None
        if not name and self.language == "Kotlin":
            name = next((c for c in n.named_children if c.type == "simple_identifier"), None)
        if name:
            return self.ident(name)
        p = n.parent
        if p and p.type in {"variable_declarator", "assignment_expression", "pair", 'init_declarator'}:
            candidate = self.field(p, "name", "left", "key", 'declarator')
            if candidate:
                return self.ident(candidate)
        return f"<lambda@{n.start_point.row + 1}:{n.start_point.column}>"

    def bind(self, u, name, expr, line=0):
        if name:
            item = dict(expr, line=line)
            rows = u["bindings"].setdefault(name.lstrip("$"), [])
            if item not in rows:
                rows.append(item)

    def walk(self, n, u: dict, prefix: str = "", owner: str = ""):
        t = n.type
        line, end = n.start_point.row + 1, n.end_point.row + 1
        if t in {'for_range_loop','for_expression','enhanced_for_statement'}:
            target=self.field(n,'declarator','pattern','name')
            source=self.field(n,'right','value')
            if target and source:
                self.bind(u,self.ident(target),value('element',base=self.expr(source)),line)
        if t in {'type_item','alias_declaration','type_definition'}:
            name=self.field(n,'name','declarator')
            target=self.field(n,'type','value')
            if name and target and name.type in {'identifier','type_identifier'}:
                # A simple type alias denotes the class itself. Converting it
                # to an instance here loses Alias::new / Alias() constructor
                # identity; actual variables convert class refs via `typed`.
                if target.type=='type_descriptor' and len(target.named_children)==1:
                    target=target.named_children[0]
                simple={'identifier','type_identifier','qualified_identifier','scoped_type_identifier'}
                alias=self.expr(target) if target.type in simple else value('typed',name=self.text(target))
                self.bind(u,self.text(name),alias,line)
                return
        if t in TYPE_NODES or t == "impl_item":
            if self.language in {'C','C++','C/C++'} and t in {'struct_specifier','class_specifier','union_specifier'} and not self.field(n,'body'):
                # A type use/forward declaration has no local constructor body.
                return
            name_node = self.field(n, "name", "type")
            if not name_node and self.language == "Kotlin":
                name_node = next((c for c in n.named_children if c.type == "type_identifier"), None)
            name = self.ident(name_node)
            if self.language=='Rust' and name_node and name_node.type=='generic_type':
                name=self.ident(self.field(name_node,'type') or name_node.named_children[0])
            if not name:
                return
            symbol = f"{prefix}.{name}" if prefix and t != "impl_item" else name
            self.classes.setdefault(symbol, dict(bases=[], fields={}, context=u["symbol"]))
            for child in n.named_children:
                if child.type in {"superclass", "super_interfaces", "base_list", "base_class_clause", "class_heritage"}:
                    for base in child.named_children:
                        if base.type == 'extends_clause':
                            self.classes[symbol]['bases'].extend(self.expr(x) for x in base.named_children)
                        else:
                            self.classes[symbol]["bases"].append(self.expr(base))
            if t=='impl_item':
                self.implementations.append(dict(owner=symbol,target=self.expr(name_node),context=u['symbol']))
            elif not owner or self.language not in {'C++','C/C++'} or u['kind'] in {'function','method','constructor'}:
                self.bind(u, name, value("class", symbol=symbol), line)
            if t not in {"impl_item", "enum_item"}:
                ctor = unit(symbol, "constructor", line, end, u["symbol"], symbol, n.start_point.column)
                ctor["constructs"] = symbol
                self.units.append(ctor)
            body = self.field(n, "body")
            if not body:
                body = next((c for c in n.named_children if c.type in {"class_body", "declaration_list", "field_declaration_list", "struct_type"}), None)
            if body:
                for c in body.named_children:
                    # Instance field initializers run at construction, static
                    # fields at class initialization; methods remain deferred.
                    if c.type in {"field_definition", "public_field_definition"}:
                        is_static = any(x.type == "static" for x in c.children)
                        dest = u if is_static else next((x for x in self.units if x.get("constructs") == symbol), u)
                        self.walk(c, dest, symbol, symbol)
                    else:
                        self.walk(c, u, symbol, symbol)
            return
        if owner and t in {'field_declaration', 'property_declaration', 'field_definition', 'public_field_definition'}:
            typ = self.field(n, 'type')
            if self.language in {'C++','C/C++'} and typ and typ.type in TYPE_NODES and self.field(typ,'body'):
                # A nested class is wrapped in a field_declaration by the C++
                # grammar. Its methods are definitions, not field type text.
                self.walk(typ,u,prefix,owner)
            declarations = [c for c in n.named_children if c.type in {'variable_declarator', 'pointer_declarator', 'field_identifier', 'identifier', 'init_declarator'}]
            declaration = self.field(n, 'declarator', 'name', 'property')
            if declaration:
                declarations = [declaration]
            wrappers = [c for c in n.named_children if c.type in {'variable_declaration'}]
            for wrapper in wrappers:
                typ = self.field(wrapper, 'type') or typ
                declarations.extend(c for c in wrapper.named_children if c.type == 'variable_declarator')
            is_static = any(c.type == 'static' or c.type == 'storage_class_specifier' and self.text(c) == 'static'
                            or c.type == 'modifiers' and any(x.type == 'static' for x in c.children) for c in n.children)
            destination = u if is_static else next((x for x in self.units if x.get('constructs') == owner), u)
            for declaration in declarations:
                name_node = self.field(declaration, 'name', 'declarator') or declaration
                name = self.ident(name_node).lstrip('$')
                if not re.fullmatch(r'\w+', name):
                    continue
                rhs = self.field(n, 'value') if t in {'field_definition','public_field_definition'} else self.field(declaration, 'value')
                annotation=value('typed',name=self.text(typ).strip(':*& ')) if typ else value('unknown')
                expr = self.expr(rhs) if rhs else annotation
                if rhs and typ and self.text(typ).strip() not in {'var','auto'}:
                    expr=value('annotated',actual=expr,annotation=annotation)
                # C++ nested receiver types are looked up in the declaring
                # class, not the translation-unit root (Outer::Inner fields).
                context=owner if self.language in {'C++','C/C++'} else u['symbol']
                self.classes[owner]['fields'].setdefault(name, []).append(dict(expr, context=context))
                if rhs:
                    self.walk(rhs, destination, prefix, owner)
                elif (self.language in {'C++', 'C/C++'} and typ
                      and typ.type in {'type_identifier', 'qualified_identifier'}
                      and declaration.type in {'identifier', 'field_identifier'}
                      and not self.library_type(typ)):
                    destination['sites'].append(dict(line=line,column=n.start_point.column,callee=self.expr(typ),args=[],kwargs={},edge_kind='implicit_constructor'))
            return
        if t in {"namespace_definition", "namespace_declaration"} or t=='mod_item' and self.language=='Rust' and self.field(n,'body'):
            name = self.ident(self.field(n, "name"))
            body = self.field(n, "body")
            if body:
                namespace = f'{prefix}.{name}' if prefix else name
                scope = f'<namespace:{namespace}>'
                destination = next((x for x in self.units if x['symbol'] == scope), None)
                if destination is None:
                    destination = unit(scope, 'module', line, end, u['symbol'], column=n.start_point.column)
                    self.units.append(destination)
                    self.bind(u, name, value('namespace', symbol=scope, name=namespace), line)
                    u['sites'].append(dict(line=line,column=n.start_point.column,callee=value('symbol',symbol=scope),args=[],kwargs={},edge_kind='namespace_initialization'))
                for c in body.named_children:
                    self.walk(c, destination, namespace, owner)
            return
        if t in {"package_declaration", "package_header", "package_clause"}:
            self.package = self.text(n).removeprefix('package').strip().rstrip(';')
            return
        if t == 'mod_item' and self.language == 'Rust':
            name = self.text(self.field(n, 'name'))
            body = self.field(n, 'body')
            if not body and name:
                self.bind(u, name, value('import', module='self::' + name, member=''), line)
                return
        if t == "preproc_include":
            path = self.text(self.field(n, "path")).strip('"<>')
            if path:
                self.imports.append(path)
            return
        if t in FUNCTION_NODES:
            body = self.field(n, "body")
            if not body and self.language == "Kotlin":
                body = next((c for c in n.named_children if c.type == "function_body"), None)
            if not body and self.language in {"Java", "Kotlin", "C#", "C", "C++", "C/C++"}:
                return  # A signature without an implementation is not a body.
            name = self.function_name(n)
            actual_owner = owner
            if self.language in {'C++', 'C/C++'} and '.' in name:
                if prefix and not owner and not name.startswith(prefix + '.'):
                    name = prefix + '.' + name
                actual_owner = name.rsplit('.', 1)[0]
            receiver = self.field(n, "receiver")
            if receiver and receiver.named_children:
                param = receiver.named_children[0]
                typ = self.field(param, "type")
                actual_owner = self.text(typ).lstrip("*")
            symbol = f"{actual_owner or prefix}.{name}" if (actual_owner or prefix) and not name.startswith((actual_owner or prefix) + ".") else name
            kind = "method" if actual_owner else "function"
            new = unit(symbol, kind, line, end, u["symbol"], actual_owner, n.start_point.column)
            if self.language in {'C', 'C++', 'C/C++'} and not actual_owner:
                new['file_local'] = bool(re.search(r'\bstatic\b', self.text(n).split('{', 1)[0]))
            # The language's own marker for "callable from outside this unit". A
            # library's public functions are entries in their own right, so the
            # marker is recorded here rather than inferred later from style.
            header = self.text(n).split('{', 1)[0]
            if self.language == 'Rust':
                new['public'] = bool(re.search(r'\bpub\b', header))
            elif self.language in {'Java', 'Kotlin', 'C#'}:
                new['public'] = (bool(re.search(r'\bpublic\b', header))
                                 or (self.language in {'Java', 'C#'} and not actual_owner))
            elif self.language in {'JavaScript', 'TypeScript'}:
                # `export` sits on an ancestor, not on the function node: it is the
                # enclosing export_statement for `export function f()`, and the
                # grandparent for `export const f = () => {}`. Reading the
                # function's own text never sees it, so walk up.
                new['public'] = bool(re.search(r'^\s*export\b', header)) or self._exported_ancestor(n)
            self.units.append(new)
            if not owner:
                self.bind(u, name, value("symbol", symbol=symbol), line)
            params = self.field(n, "parameters")
            declared_return=self.field(n,'return_type','type','returns','result')
            if declared_return and self.language in {'Rust','C','C++','C/C++','Java','Go','Kotlin','C#','TypeScript'} and declared_return.type!='parameter_list':
                new['return_annotation']=value('typed',name=self.text(declared_return).strip(':*& '))
            if not params and self.language in {'C', 'C++', 'C/C++'}:
                decl = self.field(n, 'declarator')
                while decl and not params:
                    params = self.field(decl, 'parameters')
                    decl = self.field(decl, 'declarator')
            if not params and self.language == "Kotlin":
                params = next((c for c in n.named_children if c.type == "function_value_parameters"), None)
            for p in params.named_children if params else []:
                pname = self.field(p, "name", "pattern", 'declarator', 'left')
                if p.type in {"identifier", "simple_identifier"}:
                    pname = p
                if not pname:
                    pname = next((c for c in p.named_children if c.type in {"identifier", "simple_identifier", "variable_name"}), None)
                pname_text = self.ident(pname).lstrip("$")
                if pname_text:
                    new["inputs"].append(pname_text)
                    typ = self.field(p, "type")
                    self.bind(new, pname_text, value("typed", name=self.text(typ).strip(":*& ")) if typ else value("parameter"))
            if actual_owner:
                for this in {"this", "self"}:
                    self.bind(new, this, value("instance", symbol=actual_owner))
                if self.language=='Rust':
                    self.bind(new,'Self',value('class',symbol=actual_owner))
            if re.search(r"\b(?:Override|override)\b", self.text(n)[:self.text(n).find('{')]):
                new["external_dispatch"] = True
            if receiver and receiver.named_children:
                self.bind(new, self.text(self.field(receiver.named_children[0], "name")), value("instance", symbol=actual_owner))
            if name in {"main", "Main"} and self.language in {"C", "C++", "C/C++", "Java", "Go", "Rust", "Kotlin", "C#"}:
                if self.language not in {"Java", "C#"} or re.search(r"\bstatic\b", self.text(n)[:self.text(n).find('{')]):
                    new["entry_reason"] = "language_main"
            body = self.field(n, "body")
            if not body and self.language == "Kotlin":
                body = next((c for c in n.named_children if c.type == "function_body"), None)
            if body:
                if self.language in {'C++','C/C++'}:
                    initializer=next((c for c in n.named_children if c.type=='field_initializer_list'),None)
                    if initializer:
                        self.walk(initializer,new,symbol,actual_owner)
                if body.type in CALL_NODES:
                    self.walk(body, new, symbol, actual_owner)
                else:
                    for c in body.named_children:
                        self.walk(c, new, symbol, actual_owner)
                if self.language=='Rust' and body.named_children:
                    tail=body.named_children[-1]
                    # A trailing expression without ';' is Rust's return value.
                    if tail.type not in {'let_declaration','expression_statement','return_expression','line_comment','block_comment'}:
                        new['returns'].append(self.expr(tail))
            return
        if t in {"import_statement", "import_from_statement", "import_declaration"} and self.language in {"JavaScript", "TypeScript"}:
            text = self.text(n)
            source = self.text(self.field(n, "source")).strip("\"'")
            if not source:
                return
            u["sites"].append(dict(line=line, column=n.start_point.column, callee=value("load", module=source), args=[], kwargs={}))
            clause = next((c for c in n.named_children if c.type == "import_clause"), None)
            if clause:
                for c in clause.named_children:
                    if c.type == "identifier":
                        self.bind(u, self.text(c), value("import", module=source, member="default"), line)
                    elif c.type == "namespace_import":
                        self.bind(u, self.text(c.named_children[-1]), value("import", module=source, member=""), line)
                    elif c.type == "named_imports":
                        for spec in c.named_children:
                            orig = self.field(spec, "name")
                            alias = self.field(spec, "alias") or orig
                            self.bind(u, self.text(alias), value("import", module=source, member=self.text(orig)), line)
            return
        if t == "import_spec" and self.language == "Go":
            path = self.text(self.field(n, "path")).strip('"')
            alias = self.text(self.field(n, "name")) or path.rsplit('/', 1)[-1]
            self.bind(u, alias, value("import", module=path, member=""), line)
            return
        if t in {"use_declaration", "import_declaration"} and self.language in {"Rust", "Java", "Kotlin", "C#"}:
            statement = self.text(n).strip().rstrip(';')
            # These statements come from grammar nodes, never comments/strings.
            name = re.sub(r"^(?:pub\s+)?(use|import|using)\s+(static\s+)?", "", statement)
            if "{" not in name:
                orig, _, alias = name.partition(" as ")
                mod, _, member = orig.rpartition('::' if self.language == 'Rust' else '.')
                self.bind(u, alias or member, value("import", module=mod, member=member), line)
            elif self.language == 'Rust':
                def leaves(text, prefix=''):
                    pieces=[]; depth=0; start=0
                    for i, char in enumerate(text):
                        depth += (char=='{') - (char=='}')
                        if char==',' and depth==0:
                            pieces.append(text[start:i]); start=i+1
                    pieces.append(text[start:])
                    for piece in pieces:
                        piece=piece.strip()
                        if not piece: continue
                        if '{' in piece and piece.endswith('}'):
                            head, body=piece.split('{',1)
                            yield from leaves(body[:-1],prefix+head)
                        else:
                            yield prefix+piece
                for spec in leaves(name):
                    orig, _, alias=spec.partition(' as ')
                    mod, _, member=orig.rpartition('::')
                    if member=='self':
                        self.bind(u,alias or mod.rsplit('::',1)[-1],value('import',module=mod,member=''),line)
                    elif re.fullmatch(r'\w+|\*',member):
                        self.bind(u,alias or member,value('import',module=mod,member=member),line)
            return
        if t in {"variable_declarator", "assignment_expression", "short_var_declaration", "assignment", "local_variable_declaration", 'let_declaration','init_declarator','var_spec'}:
            left = self.field(n, "name", "left", 'pattern','declarator')
            right = self.field(n, "value", "right")
            if t == "variable_declarator" and not right:
                right = next((c for c in n.named_children if c != left), None)
            expr = self.expr(right)
            annotation=self.field(n,'type')
            if t=='variable_declarator' and n.parent:
                annotation=annotation or self.field(n.parent,'type')
            if annotation and self.text(annotation).strip() not in {'var','auto'}:
                declared=value('typed',name=self.text(annotation).strip(':&* '))
                expr=value('annotated',actual=expr,annotation=declared) if right else declared
            if left:
                key = (self.ident(left) if t=='init_declarator' and self.language in {'C','C++','C/C++'}
                       else self.text(left).strip()).lstrip('$')
                if left.type == 'object_pattern':
                    for part in left.named_children:
                        orig = self.field(part, 'key')
                        alias = self.field(part, 'value')
                        if not orig:
                            orig = alias = part
                        self.bind(u, self.text(alias), value('member', base=expr, name=self.text(orig)), line)
                elif right and right.type in FUNCTION_NODES:
                    self.bind(u, key, value("symbol", symbol=f"{prefix}.{self.function_name(right)}" if prefix else self.function_name(right)), line)
                else:
                    self.bind(u, key, expr, line)
        if t == "declaration" and self.language in {"C", "C++", "C/C++"}:
            typ, decl = self.field(n, "type"), self.field(n, "declarator")
            if decl and decl.type=='function_declarator':
                u.setdefault('declared_functions',[]).append(self.ident(self.field(decl,'declarator')))
            if typ and self.text(typ)!='auto' and decl and decl.type not in {"function_declarator"}:
                name = self.ident(self.field(decl, "declarator") or decl)
                self.bind(u, name, value("typed", name=self.text(typ)), line)
                if (self.language in {'C++', 'C/C++'}
                        and typ.type in {'type_identifier', 'qualified_identifier'}
                        and decl.type == 'identifier' and not self.library_type(typ)):
                    u['sites'].append(dict(line=line,column=n.start_point.column,callee=self.expr(typ),args=[],kwargs={},edge_kind='implicit_constructor'))
        if t in {"method_reference", "callable_reference"}:
            u.setdefault("escaped_values", []).append(self.expr(n))
        if t in CALL_NODES:
            callee, args = self.call(n)
            if self.language in {"JavaScript", "TypeScript"} and expr_text(callee) in {"require", "import"}:
                module = args[0].get("value") if args else None
                if isinstance(module, str):
                    callee = value("load", module=module)
            u["sites"].append(dict(line=line, column=n.start_point.column, callee=callee, args=args, kwargs={},
                                  edge_kind="constructor" if t in {"new_expression", "object_creation_expression"} else "direct_call"))
            if expr_text(callee) == "importScripts":
                for arg in args:
                    if isinstance(arg.get("value"), str):
                        u["sites"].append(dict(line=line, column=n.start_point.column, callee=value("load", module=arg["value"]), args=[], kwargs={}))
            if expr_text(callee) == "Worker":
                target = next((m.group(1) for m in re.finditer(r"new\s+URL\(\s*['\"]([^'\"]+)['\"]", self.text(n))), None)
                if target:
                    u["sites"].append(dict(line=line, column=n.start_point.column, callee=value("load", module=target), args=[], kwargs={}))
        if t in {"return_statement", "return_expression"} and n.named_children:
            u["returns"].append(self.expr(n.named_children[-1]))
        if t == "export_statement" and self.language in {"JavaScript", "TypeScript"}:
            txt = self.text(n)
            decl = self.field(n, "declaration", "value")
            if decl:
                if decl.type in FUNCTION_NODES or decl.type in TYPE_NODES:
                    name = self.function_name(decl) if decl.type in FUNCTION_NODES else self.ident(self.field(decl, 'name'))
                    u.setdefault('exported_exprs', []).append(value('name', name=name))
                elif decl.type in {'lexical_declaration', 'variable_declaration'}:
                    for item in decl.named_children:
                        name = self.field(item, 'name')
                        if name:
                            u.setdefault('exported_exprs', []).append(value('name', name=self.text(name)))
            if "default" in txt.split()[:3] and decl:
                self.bind(u, "default", self.expr(decl), line)
            clause = next((c for c in n.named_children if c.type == "export_clause"), None)
            source = self.text(self.field(n, "source")).strip("\"'")
            if source:
                u["sites"].append(dict(line=line, column=n.start_point.column, callee=value("load", module=source), args=[], kwargs={}))
            if clause:
                for spec in clause.named_children:
                    orig = self.text(self.field(spec, "name"))
                    alias = self.text(self.field(spec, "alias")) or orig
                    self.bind(u, alias, value("import", module=source, member=orig) if source else value("name", name=orig), line)
                    u.setdefault('exported_exprs', []).append(value('name', name=alias))
        for c in n.named_children:
            self.walk(c, u, prefix, owner)

    def parse(self):
        try:
            from tree_sitter_language_pack import get_parser
            grammar = GRAMMARS[self.language]
            # JSX is not TypeScript: the plain grammar rejects a file that carries
            # it and loses every declaration in it. Measured on a Next.js page
            # (app/page.tsx), `typescript` reported has_error for the whole file
            # and found 0 function declarations, while `tsx` parsed it cleanly and
            # found the exported component. The pack ships no separate `jsx`
            # grammar, so `tsx` serves .jsx as well.
            if self.language in {"JavaScript", "TypeScript"} and self.path.lower().endswith(JSX_SUFFIXES):
                grammar = JSX_GRAMMAR
            parser = get_parser("php_only" if self.language == "PHP" and not self.raw.lstrip().startswith(b'<?') else grammar)
            tree = parser.parse(self.raw)
            # A file whose extension does not say JSX may still contain it, and the
            # failed parse then hides every function in the file. Retry with the
            # JSX grammar before accepting a broken tree.
            if (tree.root_node.has_error and grammar != JSX_GRAMMAR
                    and self.language in {"JavaScript", "TypeScript"}
                    and _looks_like_jsx(self.raw)):
                alternative = get_parser(JSX_GRAMMAR).parse(self.raw)
                if not alternative.root_node.has_error:
                    tree = alternative
                    grammar = JSX_GRAMMAR
        except (ImportError, LookupError, ValueError) as exc:
            return dict(units=[], classes={}, error=f"parser_unavailable:{exc}", parser="unavailable")
        self.walk(tree.root_node, self.units[0])
        return dict(units=self.units, classes=self.classes, implementations=self.implementations,
                    imports=self.imports, package=self.package,
                    error="syntax_error_nodes" if tree.root_node.has_error else "", parser="tree_sitter_0.25.2_pack_0.10.0")


def parse_source(text: str, language: str, path: str = "") -> dict:
    from collections import Counter
    if language == 'Python':
        result = PythonParser(text).parse()
    else:
        from .syntax_worker import parse_isolated
        result = parse_isolated(text, language, path)
    groups = {}
    for u in result['units']:
        u['declared_symbol'] = u['symbol']
        groups.setdefault(u['symbol'], []).append(u)
    for rows in groups.values():
        if len(rows) < 2:
            continue
        # Disambiguate by position, not line alone. A minified file puts every
        # function on line 1, so a line suffix cannot separate them: measured on
        # bulma-carousel.min.js, twelve distinct functions all became
        # "<...>.value@1" and the whole run was then rejected as duplicate ids.
        for u in rows:
            u['symbol'] += f"@{u['line']}:{u.get('column', 0)}"
        # Line and column can still repeat together, so a group that remains
        # ambiguous gets a distinct ordinal. Uniqueness is then guaranteed by
        # construction rather than by hoping the positions suffice.
        repeated = Counter(u['symbol'] for u in rows)
        if any(count > 1 for count in repeated.values()):
            seen = Counter()
            for u in rows:
                if repeated[u['symbol']] > 1:
                    seen[u['symbol']] += 1
                    u['symbol'] += f"#{seen[u['symbol']]}"
    # Conservative inventory for negative evidence: comments and strings count
    # as possible references too. Never infer a call from these tokens.
    result['identifier_counts'] = {name: min(count, 2) for name, count in
                                   Counter(re.findall(r'[A-Za-z_][A-Za-z_0-9]*', text)).items()}
    result.update(language=language, source_hash=hashlib.sha256(text.encode()).hexdigest())
    return result


def scanner_callables(text: str, language: str, *, parsed: dict | None = None) -> list:
    """Scanner adapter; binding is performed only by the repository resolver."""
    from fidelity_eva.repo_scan import RepoCallableInfo
    parsed = parsed if parsed is not None else parse_source(text, language)
    lines = text.splitlines()
    rows = []
    for u in parsed["units"]:
        if u["kind"] in {"constructor", "class_body", "script"}:
            continue
        if u['kind'] == 'module' and language not in {'JavaScript', 'TypeScript', 'Ruby', 'PHP'}:
            continue
        sites = []
        for s in u["sites"]:
            if s["callee"]["kind"] == "load":
                sites.append(dict(callee=s["callee"].get("module", ""), line=s["line"], kind="module_load",
                                  literal_runtime_modules=[s["callee"]["module"]]))
            else:
                sites.append(dict(callee=expr_text(s["callee"]), line=s["line"]))
        rows.append(RepoCallableInfo(
            qualified_name=u.get('declared_symbol', u['symbol']), start_line=u["line"], end_line=u["end"], kind=u["kind"],
            inputs=u["inputs"], calls=list(dict.fromkeys(s["callee"] for s in sites if s["callee"])),
            call_sites=sites, scanner_detail_mode=parsed["parser"],
            source_window="\n".join(lines[u["line"] - 1:u["end"]])))
    return rows
