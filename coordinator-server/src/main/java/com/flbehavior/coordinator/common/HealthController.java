package com.flbehavior.coordinator.common;

import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.time.Instant;
import java.util.Map;

@RestController
@RequestMapping("/api/v1/health")
public class HealthController {

    @GetMapping
    public Map<String, Object> checkHealth() {
        return Map.of(
                "service", "fl-behavior-coordinator",
                "status", "UP",
                "timestamp", Instant.now().toString()
        );
    }
}
