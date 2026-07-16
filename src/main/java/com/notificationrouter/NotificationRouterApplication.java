package com.notificationrouter;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

/**
 * Entry point. Running this class (or `mvn spring-boot:run`) starts the
 * embedded web server, wires up all @Component/@Service/@Repository/@RestController
 * beans, and opens the connection pool to whichever database the active
 * profile points at.
 */
@SpringBootApplication
public class NotificationRouterApplication {

    public static void main(String[] args) {
        SpringApplication.run(NotificationRouterApplication.class, args);
    }

}
