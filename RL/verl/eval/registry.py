from eval.evaluators import vendor as _vendor_module

# Simple wrapper to adapt function-based evaluators to the common interface
class _FunctionWrapperEvaluator:
    def __init__(self, func, supports_final_answer_only: bool = False):
        self._func = func
        self._supports_final_answer_only = supports_final_answer_only

    def evaluate(self, pred_path: str, **extra):
        use_model = extra.get("use_model", True)
        model_name = extra.get("model_name")
        if self._supports_final_answer_only:
            final_answer_only = extra.get("final_answer_only", False)
            results = self._func(
                pred_path,
                use_model=use_model,
                model_name=model_name,
                final_answer_only=final_answer_only,
            )
        else:
            results = self._func(pred_path, use_model=use_model, model_name=model_name)
        from eval import common
        acc = common.calculate_success_rate(results)
        return {"accuracy": acc, "per_item": results}

_REGISTRY = {
    "vendor": _FunctionWrapperEvaluator(_vendor_module.evaluate_file_return_array),
}


def get_evaluator(data_source: str):
    if data_source not in _REGISTRY:
        raise KeyError(f"Unknown data_source={data_source}. Available: {list(_REGISTRY.keys())}")
    return _REGISTRY[data_source]
