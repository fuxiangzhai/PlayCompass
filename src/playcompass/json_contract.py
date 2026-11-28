"""Local JSON Schema validation; no network/file reference resolution."""
import json
from jsonschema import Draft202012Validator, validators
from referencing import Registry, Resource
from referencing.jsonschema import specification_with
from referencing.exceptions import Unresolvable

SCHEMA_PROTOCOL = "local-json-schema-v4"

def _no_retrieval(uri):
    from referencing.exceptions import NoSuchResource
    raise NoSuchResource(ref=uri)

def compile_schema(shape):
    if not isinstance(shape, (dict, bool)):
        raise ValueError("JSON Schema must be an object or boolean")
    dialect = validators.validator_for(shape, default=None) if isinstance(shape, dict) and "$schema" in shape else Draft202012Validator
    if dialect is None:
        raise ValueError("Unsupported JSON Schema dialect")
    dialect.check_schema(shape)
    specification = specification_with(dialect.META_SCHEMA.get("$id", dialect.META_SCHEMA.get("id")))
    resource = Resource.from_contents(shape, default_specification=specification)
    registry = Registry(retrieve=_no_retrieval).with_resource(resource.id() or "", resource).crawl()
    def walk(current, resolver):
        if isinstance(current.contents, dict):
            for keyword in ("$ref", "$dynamicRef", "$recursiveRef"):
                if keyword not in current.contents:
                    continue
                reference = current.contents[keyword]
                if not isinstance(reference, str) or not reference.startswith("#"):
                    raise ValueError("Only local JSON Schema references are allowed")
                try:
                    resolver.lookup(reference)
                except Unresolvable:
                    raise ValueError("Unresolved local JSON Schema reference") from None
        for child in current.subresources():
            walk(child, resolver.in_subresource(child))
    walk(resource, registry.resolver_with_root(resource))
    return dialect(shape, registry=registry, format_checker=dialect.FORMAT_CHECKER)


def parse_object(text):
    def reject_constant(value):
        raise ValueError("JSON must not contain NaN or Infinity")
    def unique_object(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"JSON object contains duplicate keys: {str(key)[:60]!r} appears twice in one object; merge them into one")
            result[key] = value
        return result
    result = json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_object)
    if not isinstance(result, dict):
        raise ValueError("API result must be a JSON object")
    return result

def validate_object(validator, instance):
    error = next(validator.iter_errors(instance), None)
    if error is not None:
        # Do not echo response values into error logs or correction instructions.
        location = "/".join(str(x) for x in error.absolute_path) or "<root>"
        raise ValueError("JSON Schema violation at " + location[:160] + ": " + str(error.validator))
    return instance
