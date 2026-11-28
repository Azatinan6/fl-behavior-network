package com.flbehavior.coordinator.node;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Size;

public record RegisterNodeRequest(
        @NotBlank(message = "nodeName boş olamaz")
        @Size(max = 100)
        String nodeName,

        @NotBlank(message = "siteCode boş olamaz")
        @Size(max = 50)
        String siteCode
) {}
