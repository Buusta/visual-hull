shader_type spatial;

uniform vec3 belt_color : source_color = vec3(0.07, 0.07, 0.08);
uniform vec3 wear_color : source_color = vec3(0.20, 0.19, 0.17);
uniform float scroll_offset = 0.0;            // accumulate from script
uniform vec2 scroll_dir = vec2(0.0, 1.0);     // direction in UV space
uniform vec2 uv_scale = vec2(1.0, 6.0);       // match belt aspect ratio
uniform float noise_scale = 20.0;
uniform float bump_strength = 0.8;
uniform float rib_count = 30.0;
uniform float rib_strength = 0.25;
uniform float roughness_val : hint_range(0.0, 1.0) = 0.85;

float hash(vec2 p) {
	p = fract(p * vec2(123.34, 456.21));
	p += dot(p, p + 45.32);
	return fract(p.x * p.y);
}

float vnoise(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	vec2 u = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x),
			   mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
}

float fbm(vec2 p) {
	float v = 0.0, a = 0.5;
	for (int i = 0; i < 4; i++) {
		v += a * vnoise(p);
		p = p * 2.03 + 17.0;
		a *= 0.5;
	}
	return v;
}

float height(vec2 uv) {
	// uv is already scrolled
	vec2 p = uv * uv_scale;
	float n = fbm(p * noise_scale);
	float rib = abs(fract(dot(p, scroll_dir) * rib_count) - 0.5) * 2.0;
	return n + rib * rib_strength;
}

void fragment() {
	vec2 suv = UV + scroll_dir * scroll_offset;   // single scroll point

	float h = height(suv);
	float e = 0.0015;
	float hx = height(suv + vec2(e, 0.0)) - h;
	float hy = height(suv + vec2(0.0, e)) - h;
	vec3 n = normalize(vec3(-hx / e * bump_strength * 0.01,
							-hy / e * bump_strength * 0.01, 1.0));
	NORMAL_MAP = n * 0.5 + 0.5;

	float wear = smoothstep(0.35, 0.75, fbm(suv * uv_scale * 6.0 + 50.0));
	ALBEDO = mix(belt_color, wear_color, wear * 0.6) * (0.8 + 0.4 * h);
	ROUGHNESS = roughness_val;
	METALLIC = 0.0;
}