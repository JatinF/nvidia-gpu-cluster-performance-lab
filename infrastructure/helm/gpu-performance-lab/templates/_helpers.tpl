{{- define "gpulab.image" -}}
{{- if not .Values.image.digest -}}
{{- fail "image.digest is required (pin a validated image digest)" -}}
{{- end -}}
{{ .Values.image.repository }}@{{ .Values.image.digest }}
{{- end -}}
